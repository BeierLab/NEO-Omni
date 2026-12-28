# NEO-Omni project page

This branch contains the static project page for **From Pixels to Sounds – Towards Native Omni-Modal Understanding**. The [main branch](https://github.com/BeierLab/NEO-Omni/tree/main) hosts the model repository.

Open `index.html` in a browser to preview the site. No build step or package installation is required.

To publish, open [Settings → Pages](https://github.com/BeierLab/NEO-Omni/settings/pages), choose **Deploy from a branch**, select `project-page` and `/ (root)`, and click **Save**. Subsequent pushes to this branch update the [project page](https://beierlab.github.io/NEO-Omni/).

- **Live Demo:** Change `DEMO_URL` at the top of `site.js` when the public endpoint changes. The 9B demo runs independently and opens in a new tab.
- **Releases:** The Hugging Face links are in the model dialog in `index.html`. Remove the access notice when both checkpoints are public. Update the project citation in both branches when the preprint is posted.
- **Results:** The scores in `site.js` correspond to Tables 1 and 2. The page and CSV calculate the overall mean directly from the 11 benchmark scores.
- **Assets:** The method diagrams are from the NEO-Omni paper. The illustrations and fonts are served locally.

Typography: [Inter](assets/fonts/Inter-LICENSE.txt) and [Plus Jakarta Sans](assets/fonts/Jakarta-LICENSE.txt). Icons: [Lucide](assets/icons/LICENSE), the GitHub mark via [Simple Icons](https://simpleicons.org/), and a single-glyph [Noto Color Emoji](assets/fonts/NotoColorEmoji-LICENSE.txt) fallback for the demo button.
