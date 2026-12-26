// DSH Client 插件：在聊天输入框工具行里（发送按钮旁）提供按会话的「优化提示词」圆点开关。
// 纯 JS 实现，不依赖任何 Harness Client 包或编译步骤；只使用运行时提供的 React。
// 外观：一个正圆状态点 + 文字标签「优化提示词」（英文界面 Optimize prompt）；没有方框、胶囊底或圆角矩形。
// 状态点由内联 SVG 的 <circle> 绘制，不依赖 CSS 的 border-radius：开启 = 绿色实心圆；关闭 = 黑色空心圆环。
// 当前状态与操作说明放在悬停提示与无障碍属性里。
window.__ModuleLoader__.load({
  id: '@local/prompt-optimizer-dsh',
  factory(require) {
    const React = require('react')
    const h = React.createElement

    const NS = 'prompt-optimizer'
    const STATE_PATH = 'api/prompt-optimizer/state'
    const PLACEHOLDER_ORIGIN = 'http://dsh.internal/'
    const REQUEST_TIMEOUT_MS = 10000

    const DICT = {
      zh: {
        label: '优化提示词',
        aria: '自动优化提示词',
        titleOn: '自动优化：已开启。发送的消息会先自动优化再交给模型，点击关闭',
        titleOff: '自动优化：已关闭。发送的消息按原文交给模型，点击开启',
        loading: '正在读取自动优化开关状态…',
        saving: '正在切换自动优化开关…',
        error: '同步失败',
      },
      en: {
        label: 'Optimize prompt',
        aria: 'Auto-optimize prompts',
        titleOn: 'Auto-optimize: on. Sent messages are optimized before reaching the model. Click to turn off.',
        titleOff: 'Auto-optimize: off. Sent messages reach the model unchanged. Click to turn on.',
        loading: 'Loading the auto-optimize switch state…',
        saving: 'Updating the auto-optimize switch…',
        error: 'Sync failed',
      },
    }

    // 视觉上只有一个正圆状态点 + 一段文字：按钮本身透明、无边框、无底色，悬停也不出现胶囊背景或圆角方框。
    // 状态点是内联 SVG 的 <circle>（开=绿色实心圆 #22c55e，关=黑色空心圆环 2px #111111 描边、内部透明），
    // 由几何路径保证正圆，不依赖 CSS border-radius（上一版 50% 的圆角在实际页面里被渲染成了圆角方块）。
    const CSS_TEXT = [
      '.dsh-po-toggle{display:inline-flex;align-items:center;gap:6px;flex:none;height:28px;padding:0 4px;border:none;border-radius:0;background:transparent;color:var(--dsw-alias-label-secondary);font:inherit;font-size:12px;font-weight:500;line-height:20px;white-space:nowrap;cursor:pointer;transition:color 100ms ease}',
      '.dsh-po-toggle:disabled{cursor:default;opacity:.6}',
      '.dsh-po-toggle:focus-visible{outline:none}',
      '.dsh-po-toggle:focus-visible .dsh-po-label{text-decoration:underline;text-underline-offset:2px}',
      '.dsh-po-toggle:focus-visible .dsh-po-dot-icon{outline:2px solid var(--dsw-alias-brand-primary);outline-offset:2px;border-radius:50%}',
      '@media (hover:hover){.dsh-po-toggle:hover:not(:disabled){color:var(--dsw-alias-label-primary)}}',
      '.dsh-po-dot-icon{display:block;flex:none;width:16px;height:16px;overflow:visible}',
      '.dsh-po-label{display:inline-block;min-width:0;overflow:hidden;text-overflow:ellipsis}',
    ].join('\n')

    function injectedTransportBase() {
      const transport = globalThis.__DSH_TRANSPORT__
      const base = transport && transport.streamBaseUrl
      return typeof base === 'string' && /^https?:\/\//iu.test(base) ? base : undefined
    }

    /**
     * 取 Host 请求基准：与 dsh-bash-terminal-ts 客户端的既有约定一致，优先页面自身的
     * document.baseURI（须是 http(s) 地址，排除 about:blank、file: 等非 HTTP 基准），
     * 只有它不可用时才回退到注入的传输基准；两者都没有时返回空串，由 routeUrl 走同源相对路径。
     */
    function hostHttpBase() {
      const docBase = typeof document !== 'undefined' && typeof document.baseURI === 'string' ? document.baseURI : ''
      if (/^https?:\/\//iu.test(docBase)) {
        return docBase
      }
      return injectedTransportBase() ?? ''
    }

    /** 把相对路由 path 拼到 Host 基准目录下。 */
    function routeUrl(path) {
      const base = hostHttpBase()
      if (base === '') return '/' + path.replace(/^\/+/u, '')
      try {
        const directory = new URL(base, PLACEHOLDER_ORIGIN)
        directory.search = ''
        directory.hash = ''
        if (!directory.pathname.endsWith('/')) directory.pathname += '/'
        return new URL(path.replace(/^\/+/u, ''), directory).toString()
      } catch {
        return '/' + path.replace(/^\/+/u, '')
      }
    }

    function PromptOptimizerToggle(props) {
      const sessionId = typeof props.sessionId === 'string' ? props.sessionId : ''
      const t = typeof props.t === 'function' ? props.t : (key) => key
      // visible 默认 true：默认显示圆点；只有 Host 明确报告 available:false（配置停用）时才隐藏。
      // 首次读取失败不会让圆点消失，而是保持当前外观并在悬停提示里给出「同步失败」与原因。
      const [visible, setVisible] = React.useState(true)
      const [enabled, setEnabled] = React.useState(true)
      const [loaded, setLoaded] = React.useState(false)
      const [busy, setBusy] = React.useState(true)
      const [error, setError] = React.useState(null)
      const alive = React.useRef(true)
      const current = React.useRef(null)

      React.useEffect(() => {
        alive.current = true
        return () => {
          alive.current = false
          if (current.current) current.current.abort()
        }
      }, [])

      const begin = React.useCallback(() => {
        if (current.current) current.current.abort()
        const controller = typeof AbortController === 'function' ? new AbortController() : null
        current.current = controller
        return controller
      }, [])

      /** 带超时的 fetch：超时后中止请求并给出明确错误，外层取消则静默保留原状态。 */
      const fetchWithTimeout = React.useCallback((url, options, controller) => {
        let timer = null
        let timedOut = false
        const promise = fetch(url, {
          ...options,
          ...(controller ? { signal: controller.signal } : {}),
        }).catch((failure) => {
          if (timedOut) throw new Error('HTTP timeout')
          throw failure
        })
        if (controller) {
          timer = setTimeout(() => {
            timedOut = true
            controller.abort()
          }, REQUEST_TIMEOUT_MS)
        }
        return {
          promise,
          done: () => { if (timer !== null) clearTimeout(timer) },
        }
      }, [])

      const isCurrent = React.useCallback((controller) => {
        return alive.current && (controller === null || current.current === controller)
      }, [])

      const refresh = React.useCallback(() => {
        if (sessionId === '') return
        const controller = begin()
        setBusy(true)
        const request = fetchWithTimeout(routeUrl(STATE_PATH + '?sessionId=' + encodeURIComponent(sessionId)), {
          method: 'GET',
          credentials: 'same-origin',
          cache: 'no-store',
          headers: { accept: 'application/json' },
        }, controller)
        request.promise.then(async (response) => {
          if (!response.ok) throw new Error('HTTP ' + response.status)
          const data = await response.json().catch(() => null)
          if (!data || data.ok !== true) throw new Error((data && data.error) || 'invalid response')
          if (!isCurrent(controller)) return
          if (data.available === false) {
            setVisible(false)
            setLoaded(false)
            setError(null)
            return
          }
          setVisible(true)
          setEnabled(data.enabled === true)
          setLoaded(true)
          setError(null)
        }).catch((failure) => {
          if (failure && failure.name === 'AbortError') return
          if (!isCurrent(controller)) return
          setError((failure && failure.message) || 'request failed')
          setLoaded(false)
        }).finally(() => {
          request.done()
          if (isCurrent(controller)) setBusy(false)
        })
      }, [sessionId, begin, isCurrent, fetchWithTimeout])

      // 切换会话时重置加载/错误状态，再读取新会话的状态；卸载时由上面的 effect 中止请求。
      React.useEffect(() => {
        setEnabled(true)
        setLoaded(false)
        setError(null)
        setBusy(true)
        refresh()
      }, [refresh])

      const toggle = React.useCallback(() => {
        if (busy || sessionId === '') return
        // 读取曾失败或状态未知时，先重试读取，避免基于不确定的状态写入相反值。
        if (!loaded || error) {
          refresh()
          return
        }
        const next = !enabled
        const controller = begin()
        setBusy(true)
        setError(null)
        const request = fetchWithTimeout(routeUrl(STATE_PATH), {
          method: 'POST',
          credentials: 'same-origin',
          cache: 'no-store',
          headers: { accept: 'application/json', 'content-type': 'application/json' },
          body: JSON.stringify({ sessionId, enabled: next }),
        }, controller)
        request.promise.then(async (response) => {
          let data = null
          try {
            data = await response.json()
          } catch {}
          if (!response.ok || !data || data.ok !== true) {
            throw new Error((data && data.error) || ('HTTP ' + response.status))
          }
          if (!isCurrent(controller)) return
          if (data.available === false) {
            setVisible(false)
            setLoaded(false)
            return
          }
          setEnabled(data.enabled === true)
          setLoaded(true)
          setError(null)
          setVisible(true)
        }).catch((failure) => {
          if (failure && failure.name === 'AbortError') return
          if (!isCurrent(controller)) return
          setError((failure && failure.message) || 'request failed')
        }).finally(() => {
          request.done()
          if (isCurrent(controller)) setBusy(false)
        })
      }, [busy, loaded, error, enabled, sessionId, refresh, begin, isCurrent, fetchWithTimeout])

      if (sessionId === '' || !visible) return null
      const stateTitle = enabled ? t('titleOn') : t('titleOff')
      const title = busy
        ? t(loaded ? 'saving' : 'loading')
        : error
          ? t('error') + ': ' + error + ' — ' + stateTitle
          : stateTitle

      return h(React.Fragment, null,
        h('style', { key: 'style' }, CSS_TEXT),
        h('button', {
          key: 'button',
          type: 'button',
          role: 'switch',
          className: 'dsh-po-toggle',
          'aria-checked': enabled === true,
          'aria-label': t('aria'),
          'aria-busy': busy === true,
          title,
          disabled: busy,
          'data-prompt-optimizer-toggle': enabled === true ? 'on' : 'off',
          'data-on': enabled === true ? 'true' : 'false',
          'data-error': error ? 'true' : undefined,
          onClick: toggle,
        },
          h('svg', {
            key: 'dot',
            className: 'dsh-po-dot-icon',
            width: 16,
            height: 16,
            viewBox: '0 0 16 16',
            'aria-hidden': true,
            focusable: 'false',
          },
            h('circle', {
              cx: 8,
              cy: 8,
              r: enabled ? 7 : 6,
              fill: enabled ? '#22c55e' : 'none',
              stroke: enabled ? 'none' : '#111111',
              strokeWidth: enabled ? 0 : 2,
            }),
          ),
          h('span', { key: 'label', className: 'dsh-po-label' }, t('label')),
        ),
      )
    }

    return {
      inject: ['slots', 'locale'],
      apply(ctx) {
        ctx.effect(() => ctx.locale.register(NS, DICT))
        // conversation.input.right 位于输入框工具行内、发送按钮前的模型选择器左侧。
        ctx.slots.inject('conversation.input.right', () => ctx.slots.register({
          name: 'conversation.input.right',
          id: 'prompt-optimizer-toggle',
          order: 0,
          locale: NS,
        }, PromptOptimizerToggle))
      },
    }
  },
})
