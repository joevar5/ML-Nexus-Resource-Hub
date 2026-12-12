# Engineering Blog Dissections

How real teams built ML infrastructure in production (Meta, OpenAI, Uber, Character.AI, Stripe, Spotify and others): the constraint they hit, the trade-off they made, and the idea worth stealing.

The live list is in the site's **Engineering Blog Dissections** view (`#dissections`). Its data lives in `dissectionSections` in `js/app.js`.

Each card has **Read ↗** (the original post) and **Learn the core →**, a side panel with six tabs: about, problem, how they solved it (animated), takeaways, in production, quiz. Panel content is in `animations/dissections/<id>.core.json` + `<id>.scenes.json`. To add one, or to reuse the panel in another section, follow `animations/LEARN-THE-CORE.md`.
