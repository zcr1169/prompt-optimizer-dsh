// DSH Host 插件入口：在用户消息进入主模型之前，先让模型把它优化一遍。
import { normalizeConfig, resolveRoute, rewriteMessages, textOfMessage } from './lib/optimizer.js'
import { STATE_ROUTE_PATH, createSessionToggleStore, createStateHandler } from './lib/toggle.js'
import { LearningStore, appendPreferencesToPrompt } from './lib/learning.js'
export { Config } from './lib/config-schema.js'

export const name = 'prompt-optimizer-dsh'
export const inject = ['llm']

export const AUXILIARY_TASK_ID = 'prompt-optimizer'
export const AUXILIARY_SETTINGS_NS = `auxiliary-model-${AUXILIARY_TASK_ID}`

/**
 * 接入 DSH 0.4 的「辅助模型」设置入口：在「设置 → 辅助模型 → 提示词优化」里
 * 让用户选择优化专用模型（留空或选「当前对话模型」时跟随当前对话的模型）。
 * 没有 auxiliaryModel 服务时返回 null，沿用 config.provider/model 或会话模型。
 */
function bindOptimizerModelSlot(ctx, logger) {
  if (typeof ctx.get !== 'function' || typeof ctx.inject !== 'function') return null
  const initial = ctx.get('auxiliaryModel')
  if (!initial || typeof initial.register !== 'function' || typeof initial.select !== 'function') return null

  const descriptor = {
    id: AUXILIARY_TASK_ID,
    settingsNs: AUXILIARY_SETTINGS_NS,
    defaultModel: 'primary',
    defaultEffort: 'inherit',
    label: { en: 'Prompt optimizer', zh: '提示词优化' },
  }
  const entryId = typeof ctx.fiber?.entry?.options?.id === 'string' ? ctx.fiber.entry.options.id : ''
  if (entryId !== '') descriptor.rowId = entryId
  try {
    if (typeof initial.checkDeclaration === 'function') initial.checkDeclaration(descriptor)
  } catch (error) {
    logger.warn(`辅助模型任务声明冲突，将按原模型路由优化：${error instanceof Error ? error.message : String(error)}`)
    return null
  }
  ctx.inject(['auxiliaryModel'], (child) => {
    child.effect(() => child.auxiliaryModel.register(descriptor))
  })
  return {
    async resolve(primary, signal) {
      const active = ctx.get('auxiliaryModel')
      if (!active || typeof active.select !== 'function') return null
      return active.select(descriptor, (message) => logger.warn(message), primary, signal)
    },
  }
}

/** 安全日志：优先用 Cordis 注入的 logger，任何日志失败都不影响主流程。 */
function createLogger(ctx) {
  const write = (level, message) => {
    try {
      const logger = ctx?.logger
      if (logger && typeof logger[level] === 'function') {
        logger[level](message)
        return
      }
    } catch {}
    try {
      const fallback = level === 'warn' ? console.warn : console.info
      fallback(message)
    } catch {}
  }
  return {
    info: (message) => write('info', `[prompt-optimizer] ${message}`),
    warn: (message) => write('warn', `[prompt-optimizer] ${message}`),
  }
}

/** 仅在 learning=true 时创建学习存储；初始化异常时降级为不学习，不影响优化。 */
function createLearning(config, logger) {
  if (config.learning !== true) return null
  try {
    return new LearningStore()
  } catch (error) {
    logger.warn(`自动学习初始化失败，将按原指令继续优化：${error instanceof Error ? error.message : String(error)}`)
    return null
  }
}

/**
 * 监听 agent/pre-step：先让下游（含默认处理）给出 decision，再把其中真正的用户消息
 * 逐条优化并返回新的 decision；任何异常都保留原消息，绝不阻断主流程。
 */
export function apply(ctx, rawConfig = {}) {
  const config = normalizeConfig(rawConfig)
  const toggles = createSessionToggleStore()

  // 输入框开关的读写接口。即使配置停用也提供，让 Client 能得知并隐藏开关。
  if (typeof ctx.inject === 'function') {
    ctx.inject(['webServer'], (webCtx) => {
      webCtx.effect(
        () => webCtx.webServer.register({
          kind: 'exact',
          path: STATE_ROUTE_PATH,
          handler: createStateHandler({ store: toggles, isAvailable: () => config.enabled }),
        }),
        'prompt-optimizer: state route',
      )
    })
  }
  if (!config.enabled) return
  const logger = createLogger(ctx)
  const learning = createLearning(config, logger)
  const modelSlot = bindOptimizerModelSlot(ctx, logger)

  ctx.on('agent/pre-step', async (payload, next) => {
    const decision = await next()
    if (!decision || decision.kind !== 'enter' || !Array.isArray(decision.messages)) return decision
    if (decision.messages.length === 0) return decision
    if (payload?.signal?.aborted) return decision
    // 用户在当前会话把输入框里的开关关掉时，不做任何优化调用，原样交给主模型。
    // 0.4.0 的公开契约只声明 agent.id（SessionId）；运行时仍保留 agent.session.id，
    // 两种形状都兼容，避免未来版本移除 session 后按会话开关与自学习失效。
    const sessionId = payload?.agent?.session?.id ?? payload?.agent?.id
    if (!toggles.isEnabled(sessionId)) return decision

    try {
      // 零操作自学习：先看这一步的用户文本是不是对上一次优化行为的明确纠正（例如「以后优化时
      // 保留我的语气，别扩写」「别改我的原话」）。是则记录到本地偏好文件；
      // 偏好只在本机保存用户的纠正原句，随后作为 system 指令的附加段落随优化请求发送，不增加额外调用。
      let effectiveConfig = config
      if (learning) {
        try {
          for (const message of decision.messages) {
            if (message?.role !== 'user' || message.source?.kind !== 'user') continue
            const text = textOfMessage(message).trim()
            if (text === '') continue
            if (learning.observeUserMessage(sessionId, text)) {
              logger.info(`已自动记录一条改写偏好（当前共 ${learning.preferences().length} 条）`)
            }
          }
          const systemPrompt = appendPreferencesToPrompt(config.systemPrompt, learning.preferences())
          if (systemPrompt !== config.systemPrompt) effectiveConfig = { ...config, systemPrompt }
        } catch (error) {
          logger.warn(`自动学习读写失败，本次按原指令优化：${error instanceof Error ? error.message : String(error)}`)
        }
      }
      // 优化模型优先级：设置 → 辅助模型 → 提示词优化（留空则跟随当前对话模型）
      // > 插件专属设置页 optimizerModel > 插件配置 provider/model > 当前对话模型。
      const primaryRoute = resolveRoute(config, payload?.modelSelection)
      const explicit = config.optimizerModel
      const explicitRoute = explicit && typeof explicit === 'object'
        && typeof explicit.provider === 'string' && explicit.provider !== ''
        && typeof explicit.model === 'string' && explicit.model !== ''
        ? { provider: explicit.provider, model: explicit.model }
        : undefined
      if (explicitRoute !== undefined) {
        effectiveConfig = {
          ...effectiveConfig,
          provider: explicitRoute.provider,
          model: explicitRoute.model,
        }
      } else if (modelSlot && primaryRoute !== undefined) {
        try {
          const picked = await modelSlot.resolve(primaryRoute, payload?.signal)
          if (picked?.route) {
            effectiveConfig = {
              ...effectiveConfig,
              provider: picked.route.provider,
              model: picked.route.model,
              ...(picked.requestedEffort === undefined ? {} : { reasoningEffort: picked.requestedEffort }),
            }
          }
        } catch (error) {
          logger.warn(`读取优化模型设置失败，已沿用当前模型路由：${error instanceof Error ? error.message : String(error)}`)
        }
      }
      const result = await rewriteMessages({
        llm: ctx.llm,
        config: effectiveConfig,
        modelSelection: explicitRoute !== undefined
          ? { ...(payload?.modelSelection ?? {}), ...explicitRoute }
          : payload?.modelSelection,
        messages: decision.messages,
        sessionId,
        signal: payload?.signal,
        logger,
      })
      if (!result.changed) return decision
      if (learning) {
        try {
          learning.noteOptimized(sessionId)
        } catch {}
      }
      return { ...decision, messages: result.messages }
    } catch (error) {
      logger.warn(`优化流程异常，已回退原消息：${error instanceof Error ? error.message : String(error)}`)
      return decision
    }
  })
}
