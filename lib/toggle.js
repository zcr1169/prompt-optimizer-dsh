// 每个会话的「自动优化」开关状态与会话开关的 HTTP 接口。
// 只保存在 Host 进程内存中：Host 重启或插件重载后恢复为默认开启（按会话无记录即视为开启）。

export const STATE_ROUTE_PATH = '/api/prompt-optimizer/state'
export const MAX_TOGGLE_SESSIONS = 2000

const MAX_BODY_BYTES = 16 * 1024
const MAX_SESSION_ID_CHARS = 200
const CONTROL_CHARS = /[\u0000-\u001f\u007f]/u

/** 会话 id 必须是长度合理的非控制字符串（DSH 的 id 形如 session-<uuid>）。 */
export function isValidSessionId(value) {
  return typeof value === 'string'
    && value.length > 0
    && value.length <= MAX_SESSION_ID_CHARS
    && !CONTROL_CHARS.test(value)
}

/**
 * 会话级开关存储：默认开启，只记录被用户关闭的会话；超过上限时淘汰最早关闭的记录。
 * 没有 sessionId 的调用一律视为开启，保持向后兼容与未知会话的原有行为。
 */
export function createSessionToggleStore(maxDisabled = MAX_TOGGLE_SESSIONS) {
  const limit = Number.isInteger(maxDisabled) && maxDisabled > 0 ? maxDisabled : MAX_TOGGLE_SESSIONS
  const disabled = new Map()
  return {
    isEnabled(sessionId) {
      return !(typeof sessionId === 'string' && disabled.has(sessionId))
    },
    setEnabled(sessionId, enabled) {
      if (!isValidSessionId(sessionId)) throw new TypeError('invalid sessionId')
      if (typeof enabled !== 'boolean') throw new TypeError('invalid enabled')
      disabled.delete(sessionId)
      if (enabled === false) {
        disabled.set(sessionId, true)
        while (disabled.size > limit) {
          const oldest = disabled.keys().next().value
          disabled.delete(oldest)
        }
      }
      return enabled
    },
    size() {
      return disabled.size
    },
    clear() {
      disabled.clear()
    },
  }
}

/**
 * 生成挂到 ctx.webServer.register({ kind: 'exact', path: STATE_ROUTE_PATH, handler }) 的 handler。
 * GET  ?sessionId=<id>               → { ok: true, available, enabled }
 * POST { sessionId: <id>, enabled }  → { ok: true, available: true, enabled }
 *
 * 准入（认证、来源检查）由 webServer 按路由的默认 required 策略完成；这里只处理参数与 JSON。
 * isAvailable() 返回 false（插件配置 enabled=false）时 GET 报告 available:false，POST 拒绝。
 */
export function createStateHandler({ store, isAvailable = () => true }) {
  return function handleStateRequest(req, res) {
    let responded = false
    const reply = (status, body, extraHeaders = {}) => {
      if (responded) return
      responded = true
      try {
        res.writeHead(status, {
          'content-type': 'application/json; charset=utf-8',
          'cache-control': 'no-store',
          ...extraHeaders,
        })
        res.end(JSON.stringify(body))
      } catch {}
    }

    try {
      const method = typeof req?.method === 'string' ? req.method.toUpperCase() : ''
      const url = new URL(typeof req?.url === 'string' ? req.url : '/', 'http://dsh.internal')
      if (method === 'GET') {
        if (!isAvailable()) {
          reply(200, { ok: true, available: false, enabled: false })
          return
        }
        const sessionId = url.searchParams.get('sessionId')
        if (!isValidSessionId(sessionId)) {
          reply(400, { ok: false, error: 'invalid-session' })
          return
        }
        reply(200, { ok: true, available: true, enabled: store.isEnabled(sessionId) })
        return
      }
      if (method !== 'POST') {
        reply(405, { ok: false, error: 'method-not-allowed' }, { allow: 'GET, POST' })
        return
      }
      if (!isAvailable()) {
        reply(409, { ok: false, error: 'disabled' })
        return
      }

      let settled = false
      let size = 0
      let tooLarge = false
      const chunks = []
      req.on('error', () => {
        if (settled) return
        settled = true
        reply(400, { ok: false, error: 'bad-request' })
      })
      req.on('data', (chunk) => {
        if (settled) return
        const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk))
        size += buffer.length
        if (size > MAX_BODY_BYTES) {
          tooLarge = true
          chunks.length = 0
          return
        }
        chunks.push(buffer)
      })
      req.on('end', () => {
        if (settled) return
        settled = true
        if (tooLarge) {
          reply(413, { ok: false, error: 'payload-too-large' })
          return
        }
        let body
        try {
          body = JSON.parse(Buffer.concat(chunks).toString('utf8') || 'null')
        } catch {
          reply(400, { ok: false, error: 'invalid-json' })
          return
        }
        if (!body || typeof body !== 'object' || Array.isArray(body)
          || !isValidSessionId(body.sessionId) || typeof body.enabled !== 'boolean') {
          reply(400, { ok: false, error: 'invalid-request' })
          return
        }
        let enabled
        try {
          enabled = store.setEnabled(body.sessionId, body.enabled)
        } catch {
          reply(400, { ok: false, error: 'invalid-request' })
          return
        }
        reply(200, { ok: true, available: true, enabled })
      })
    } catch {
      reply(400, { ok: false, error: 'bad-request' })
    }
  }
}
