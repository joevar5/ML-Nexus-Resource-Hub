// Short lesson URLs (#infra/p1/mod-001-python-fundamentals/...). Shared by the site (app.js)
// and scripts/build-index.js, which writes them into the AI skill's catalog.
const SLUG_ROOTS = { 'AI Infrastructure Engineer': 'infra', 'GenAI Atlas': 'atlas', 'ML and GenAI System Design': 'sd', 'Engineering Blog Dissections': 'blogs' };
const slugFor = path => path.replace(/\.md$/i, '').split('/')
    .filter(s => !/^(lessons|lecture-notes)$/i.test(s))
    .map((s, i) => (i === 0 && SLUG_ROOTS[s]) || (/^Phase (\d+)\b/i.test(s) ? 'p' + s.match(/\d+/)[0]
        : s.toLowerCase().replace(/&/g, 'and').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')))
    .join('/');
if (typeof module !== 'undefined') module.exports = { slugFor };
