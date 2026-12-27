// 插件专属设置页的 Config schema（DSH 0.4 的设置表单由 plugin.Config 投影生成）。
// 工作区 link 安装的插件在加载时无法访问宿主内部的 @deepseek-ai/schemastery，
// 因此这里提供一个零依赖、与宿主 native schema 兼容的最小实现：
// - 满足 isNativeConfigSchema 的 Symbol.for('schemastery')/type/meta 约定；
// - 提供 ~standard.validate 供 Cordis 校验配置；
// - 每个字段的 toJSON() 返回宿主 schemastery 可解析的 JSON Schema，
//   且标记 x-cordis.volatile，设置页改动即时生效，无需重载插件。

const SCHEMASTERY = Symbol.for('schemastery')

function field(type, defaultValue, json) {
  return {
    [SCHEMASTERY]: true,
    type,
    meta: { volatile: true },
    default: defaultValue,
    toJSON() {
      return {
        default: defaultValue,
        'x-cordis': { volatile: true },
        ...json,
      }
    },
  }
}

const nullable = (type) => ({ anyOf: [{ type: [type, 'null'] }] })

const dict = {
  enabled: field('boolean', true, nullable('boolean')),
  provider: field('string', '', nullable('string')),
  model: field('string', '', nullable('string')),
  reasoningEffort: field('string', '', nullable('string')),
  systemPrompt: field('string', '', nullable('string')),
  maxOutputTokens: field('number', 2048, nullable('number')),
  timeoutMs: field('number', 45000, nullable('number')),
  minChars: field('number', 1, nullable('number')),
  maxChars: field('number', 24000, nullable('number')),
  appendOriginal: field('boolean', false, nullable('boolean')),
  learning: field('boolean', true, nullable('boolean')),
}

/** 插件专属设置页的 native Config schema。 */
export const Config = {
  [SCHEMASTERY]: true,
  type: 'object',
  meta: { volatile: false },
  dict,
  '~standard': {
    version: 1,
    vendor: 'prompt-optimizer-dsh',
    validate(value) {
      return { value: value === undefined || value === null ? {} : value }
    },
  },
  toJSON() {
    return {
      $schema: 'https://json-schema.org/draft/2020-12/schema',
      type: 'object',
      'x-cordis': { volatile: false },
      properties: Object.fromEntries(Object.entries(dict).map(([key, value]) => [key, value.toJSON()])),
      default: {},
    }
  },
}
