// Conventional Commits grammar for this project: <type>(<area>): subject
// Keep the scopes in sync with the `area:` labels and .github/workflows/pr-title.yml.
module.exports = {
  extends: ['@commitlint/config-conventional'],
  rules: {
    'type-enum': [
      2,
      'always',
      ['feat', 'fix', 'docs', 'chore', 'test', 'style', 'refactor', 'perf', 'ci'],
    ],
    'scope-enum': [2, 'always', ['pipeline', 'mesh', 'viewer', 'eval', 'docs', 'repo']],
    'scope-empty': [2, 'never'],
    'subject-case': [0],
    'header-max-length': [2, 'always', 100],
  },
}
