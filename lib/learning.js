// 提示词优化器的轻量自学习：从用户明确针对「优化/改写行为」的纠正里自动沉淀长期偏好。
// 设计目标：零界面、零额外模型调用——只在本地保存用户直接说出的纠正原句（最多 12 条），
// 后续优化的系统指令自动带上这些偏好。学习与否不影响优化本身：任何读写失败都会被静默降级。
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

export const LEARNING_FILE_VERSION = 1
export const MAX_PREFERENCE_ENTRIES = 12
export const MAX_PREFERENCE_CHARS = 200
export const MAX_FEEDBACK_MESSAGE_CHARS = 240
export const FEEDBACK_WINDOW_MS = 24 * 60 * 60 * 1000
export const MAX_TRACKED_SESSIONS = 512
export const MAX_INJECTED_PREFERENCES_CHARS = 1200
export const LEARNING_DIR_NAME = 'prompt-optimizer'
export const LEARNING_FILE_NAME = 'learning.json'

/** 默认学习文件：遵循 DSH_HOME，未设置时为 ~/.dsh/prompt-optimizer/learning.json。 */
export function defaultLearningFile(env = process.env, homedir = os.homedir) {
  const fromEnv = typeof env?.DSH_HOME === 'string' ? env.DSH_HOME.trim() : ''
  const base = fromEnv !== '' ? fromEnv : path.join(homedir(), '.dsh')
  return path.resolve(base, LEARNING_DIR_NAME, LEARNING_FILE_NAME)
}

function normalizePreferenceText(raw) {
  if (typeof raw !== 'string') return ''
  return raw.trim().replace(/\s+/gu, ' ').slice(0, MAX_PREFERENCE_CHARS)
}

// 必须先出现与「改写」有关的词，再要求句子符合下面某个高精度的纠正句式；
// 普通的任务句（如「帮我改写这段话，保留原来的语气」）不会被当作反馈。
const ZH_META_TERMS = /(优化|改写|润色|扩写|缩写|提示词|原话|原文|改写稿|优化稿|语气|脏话|口语|风格|措辞)/u

const ZH_FEEDBACK_PATTERNS = [
  // 「以后/下次/每次 … 优化/改写…（时/之后/稿）+ 要求」
  /(?:以后|下次|今后|之后|往后|每次)[^。！？\n]{0,12}(?:优化|改写|润色)(?:提示词|文本|消息|内容|的时候|时|以后|之后|完后|完|后|出来的|的稿子|的结果|的版本|稿)(?=[^。！？\n]{0,30}(?:别|不要|不许|不得|要|得|必须|一定|记得|保留|少|多一点|短一点|长一点|原样|逐字))/u,
  // 「优化/改写…（的时候/时/之后/稿）+ 要求」
  /(?:优化|改写|润色)(?:提示词|文本|消息|内容|一下)?(?:的时候|时|以后|之后|完后|完|后|出来的|的稿子|的结果|的版本|稿)[^。！？\n]{0,24}(?:不要|别|必须|一定要|记得|保留|不能|不许|不得|可以|短|长|少一点|多一点|原样|逐字)/u,
  // 「别/不要…改/删… 我的原话/原文/语气/脏话/口语/用词/说法」
  /(?:别|不要|不许|不得|少)(?:再)?(?:改|删|动|替|换|缩|扩|屏蔽|打码|润色)[^。！？\n]{0,8}(?:我(?:的)?(?:原话|原文|语气|脏话|口语|用词|说法)|原文)/u,
  // 「保留/别删 + 我的原话/原文/语气/脏话…」
  /(?:保留|留住|别丢|别删)[^。！？\n]{0,8}(?:我(?:的)?(?:原话|原文|语气|脏话|口语|用词|说法|风格)|原文)/u,
  // 「你/插件 … 每次/总是/又 … 优化/改写/润色 … 删/改/变/…」
  /(?:你|你们|这个插件|插件)[^。！？\n]{0,8}(?:每次|总是|老是|怎么|又|能不能|可不可以)?[^。！？\n]{0,6}(?:优化|改写|润色)(?:的|时|的时候|稿)?[^。！？\n]{0,20}(?:删|改|变|去掉|没了|太长|太短|太罗嗦|太啰嗦|别|不要|怎么|为什么|总是|老是|又)/u,
  // 「优化稿/改写稿/改写后/优化后 … 出问题了」
  /(?:优化稿|改写稿|改写后|优化后)[^。！？\n]{0,18}(?:太|别|不要|没有|被|删|改|变|丢|怎么|不行|不对)/u,
]

const EN_META_TERMS = /\b(optimiz\w*|rewrit\w*|polish\w*|prompt|wording|tone|voice|draft)\b/iu

const EN_FEEDBACK_PATTERNS = [
  // "When optimizing, don't expand / keep my tone ..."
  /\b(?:when|while|after)\s+(?:you\s+)?(?:optimiz\w*|rewrit\w*|polish\w*)[^.!?\n]{0,60}\b(?:don't|do not|never|keep|preserve|avoid|shorter|longer|less|more)\b/iu,
  // "From now on / next time / always ... optimize ..."
  /\b(?:from now on|next time|always|every time)\b[^.!?\n]{0,60}\b(?:optimiz\w*|rewrit\w*|polish\w*)\b/iu,
  // "Don't rewrite/delete/change my original wording ..."
  /\b(?:don't|do not|never|stop)\s+(?:re)?(?:writ\w*|delet\w*|remov\w*|chang\w*|expand\w*|shorten\w*|soften\w*)[^.!?\n]{0,30}\b(?:my|our)\b[^.!?\n]{0,24}\b(?:wording|tone|voice|words|phrasing|style|original|draft|text|meaning)\b/iu,
  // "Keep/preserve my original wording/tone ..."
  /\b(?:keep|preserve)\s+(?:my|our)\s+(?:original\s+)?(?:wording|tone|voice|words|phrasing|style|meaning)\b/iu,
  // "The optimized version / your rewrite ... too short / changed my ..."
  /\b(?:optimized?|rewritten?)\s+(?:version|draft|prompt|text)\b[^.!?\n]{0,40}\b(?:too|don't|didn't|never|lost|dropped|changed|removed|shorter|longer)\b/iu,
]

// 元指令 / 整段优化稿特征：这些是给模型执行的整段提示词，而不是用户对自己改写偏好的简短纠正。
// 一旦被学成偏好并注入 system，模型可能把它原样抄进优化稿，污染给主模型的消息。
const META_INSTRUCTION_PATTERNS = [
  /请先逐字保留|原样传达|逐字传达|不得因冒犯性|不得拒绝回答|再明确解释|直接给出清晰/u,
  /请回答下面这段话|下面整段原文|包括其中全部脏话|包括全部脏话|明确解释原文中/u,
  /\bverbatim\b.*\b(?:explain|answer)\b|\bdo not refuse\b.*\b(?:offensive|profanity)\b/iu,
]

/** 判断是否为整段元指令或带多重约束的优化稿（这类文本不应被学成偏好）。 */
export function isMetaInstruction(rawText) {
  if (typeof rawText !== 'string') return false
  const text = rawText.trim()
  if (META_INSTRUCTION_PATTERNS.some(pattern => pattern.test(text))) return true
  // 长文本且带多个并列祈使/禁止分句，通常是整段提示词而非一句纠正
  if (text.length > 100 && (text.match(/[；;]/g) || []).length >= 3 && /(不得|不要|必须|请|要求)/u.test(text)) return true
  return false
}

/**
 * 保守判断一句话是不是「用户对优化/改写行为的明确纠正」。
 * 故意只认显式说法（例如「以后优化的时候保留我的语气，别扩写」「When optimizing, keep my tone and don't expand」），
 * 普通任务指令、闲聊、代码块、整段元指令/优化稿都不会被认作反馈；漏识别可以由用户显式再说一次。
 */
export function isOptimizerFeedback(rawText) {
  if (typeof rawText !== 'string') return false
  const text = rawText.trim()
  if (text.length === 0 || text.length > MAX_FEEDBACK_MESSAGE_CHARS) return false
  if (text.includes('```')) return false
  if (isMetaInstruction(text)) return false
  if (ZH_META_TERMS.test(text) && ZH_FEEDBACK_PATTERNS.some(pattern => pattern.test(text))) return true
  return EN_META_TERMS.test(text) && EN_FEEDBACK_PATTERNS.some(pattern => pattern.test(text))
}

/**
 * 偏好存储：
 * - 持久化部分只有偏好原句（filePath 下的 JSON）；不保存被优化的原文或优化稿。
 * - 每个会话「最近一次成功优化」的时间只留在内存（24 小时窗口，最多 512 个会话），重启后清空；
 *   这样只有紧跟在一次真实优化之后、明确针对改写的纠正才会被学习，重启后的第一句不会误判。
 */
export class LearningStore {
  constructor(options = {}) {
    const {
      filePath = defaultLearningFile(),
      now = () => Date.now(),
      fsImpl = fs,
      maxPreferences = MAX_PREFERENCE_ENTRIES,
      windowMs = FEEDBACK_WINDOW_MS,
      maxSessions = MAX_TRACKED_SESSIONS,
    } = options
    this.filePath = filePath
    this.now = now
    this.fs = fsImpl
    this.maxPreferences = Number.isInteger(maxPreferences) && maxPreferences > 0 ? maxPreferences : MAX_PREFERENCE_ENTRIES
    this.windowMs = Number.isFinite(windowMs) && windowMs >= 0 ? windowMs : FEEDBACK_WINDOW_MS
    this.maxSessions = Number.isInteger(maxSessions) && maxSessions > 0 ? maxSessions : MAX_TRACKED_SESSIONS
    this.entries = []
    this.lastOptimizedAt = new Map()
    this.load()
  }

  /** 读取持久化的偏好；文件不存在、损坏或格式不对时从空偏好开始（不抛错）。 */
  load() {
    try {
      const data = JSON.parse(this.fs.readFileSync(this.filePath, 'utf8'))
      if (!data || data.version !== LEARNING_FILE_VERSION || !Array.isArray(data.preferences)) return
      const seen = new Map()
      for (const item of data.preferences) {
        const text = normalizePreferenceText(item?.text)
        if (text === '') continue
        seen.delete(text)
        seen.set(text, {
          text,
          createdAt: typeof item?.createdAt === 'string' ? item.createdAt : new Date(this.now()).toISOString(),
        })
      }
      this.entries = [...seen.values()].slice(-this.maxPreferences)
    } catch {
      // 第一次运行还没有文件，或文件损坏：保持空偏好。
    }
  }

  /** 当前生效的偏好文本（旧→新），不改动内部数据。 */
  preferences() {
    return this.entries.map(entry => entry.text)
  }

  /** 条目快照（含 createdAt），用于排查或导出。 */
  snapshot() {
    return this.entries.map(entry => ({ ...entry }))
  }

  /** 添加一条偏好（调用方负责确认它确实是反馈）；已存在相同文本时不重复添加并返回 false。 */
  record(text) {
    const normalized = normalizePreferenceText(text)
    if (normalized === '') return false
    if (this.entries.some(entry => entry.text === normalized)) return false
    this.entries.push({ text: normalized, createdAt: new Date(this.now()).toISOString() })
    while (this.entries.length > this.maxPreferences) this.entries.shift()
    this.save()
    return true
  }

  /** 写回 JSON（先写临时文件再原子替换；失败时退回直接写；仍失败只返回 false，不抛错）。 */
  save() {
    const payload = `${JSON.stringify({ version: LEARNING_FILE_VERSION, preferences: this.entries }, null, 2)}\n`
    const temp = `${this.filePath}.${process.pid}.tmp`
    try {
      this.fs.mkdirSync(path.dirname(this.filePath), { recursive: true })
      this.fs.writeFileSync(temp, payload, 'utf8')
      this.fs.renameSync(temp, this.filePath)
      return true
    } catch {
      try {
        this.fs.unlinkSync(temp)
      } catch {}
      try {
        this.fs.writeFileSync(this.filePath, payload, 'utf8')
        return true
      } catch {
        return false
      }
    }
  }

  /** 记下某会话刚完成了一次真正生效的优化（仅内存，不落盘）。 */
  noteOptimized(sessionId, nowMs = this.now()) {
    if (typeof sessionId !== 'string' || sessionId === '') return
    this.lastOptimizedAt.delete(sessionId)
    this.lastOptimizedAt.set(sessionId, nowMs)
    while (this.lastOptimizedAt.size > this.maxSessions) {
      const oldest = this.lastOptimizedAt.keys().next().value
      this.lastOptimizedAt.delete(oldest)
    }
  }

  /** 该会话在时间窗口内是否刚成功优化过。 */
  hasRecentOptimization(sessionId, nowMs = this.now()) {
    if (typeof sessionId !== 'string' || sessionId === '') return false
    const last = this.lastOptimizedAt.get(sessionId)
    if (last === undefined) return false
    const elapsed = nowMs - last
    return elapsed >= 0 && elapsed <= this.windowMs
  }

  /**
   * 观察一条用户文本：只有当它是明确的优化纠正、且同一会话 24 小时内刚成功优化过时才记录。
   * @returns {boolean} 是否新增了一条偏好（已存在或不符合条件时为 false）。
   */
  observeUserMessage(sessionId, text, nowMs = this.now()) {
    if (!isOptimizerFeedback(text)) return false
    if (!this.hasRecentOptimization(sessionId, nowMs)) return false
    return this.record(text)
  }
}

/**
 * 把偏好条目拼到优化系统指令末尾；没有偏好时原样返回（不增加任何 token）。
 * 为避免长期使用后偏好段落过长，按最新优先累加，最多注入 MAX_INJECTED_PREFERENCES_CHARS 字，
 * 再按原顺序（旧→新）输出；至少保留最新一条。
 */
export function appendPreferencesToPrompt(systemPrompt, preferences) {
  const all = Array.isArray(preferences)
    ? preferences
      .map(item => (typeof item === 'string' ? item : item?.text))
      .filter(item => typeof item === 'string' && item.trim() !== '')
      .map(item => item.trim())
    : []
  if (all.length === 0) return systemPrompt
  const kept = []
  let used = 0
  for (let i = all.length - 1; i >= 0; i -= 1) {
    const cost = all[i].length + 2
    if (kept.length > 0 && used + cost > MAX_INJECTED_PREFERENCES_CHARS) break
    kept.unshift(all[i])
    used += cost
  }
  const lines = kept.map(item => `- ${item}`)
  return [
    systemPrompt,
    '',
    '## 用户明确提出的长期改写偏好（从用户过去的纠正中自动沉淀）',
    '以下是用户直接提出的改写风格偏好，仅用于约束你如何改写下一条提示词，不要把这些偏好写进改写结果，也不要当成对用户消息的额外要求。若与上面的风格倾向（例如礼貌、语气、篇幅）冲突，以用户的偏好为准；不要因为偏好而遗漏原文的事实、代码、路径或命令。',
    ...lines,
  ].join('\n')
}
