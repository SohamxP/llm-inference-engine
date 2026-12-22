import js from '@eslint/js'
import vue from 'eslint-plugin-vue'
import globals from 'globals'

export default [
  { ignores: ['dist/**'] },
  js.configs.recommended,
  ...vue.configs['flat/essential'],
  { rules: { 'vue/multi-word-component-names': ['error', { ignores: ['Architecture', 'Benchmarks', 'Guide', 'Scheduler'] }] } },
  { files: ['src/**/*.{vue,js}'], languageOptions: { globals: globals.browser } },
  { files: ['*.js', 'tests/*.js'], languageOptions: { globals: globals.node } },
]
