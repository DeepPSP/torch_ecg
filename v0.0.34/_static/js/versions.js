// Version switcher of the theme on the multi-version site (docs/build_docs.py).
//
// The theme links to the same page in another version by joining the address
// of that version with the path of the page, and lets the browser resolve the
// result against the page: in the menus of the switcher, and in the banner of
// the pages that are not of the latest release.  The addresses in
// versions.json are relative to the root of the site ("v0.0.33/"), so that no
// address of the site enters the build.  The pages are in the directory of
// their version, one level below the root of the site or further down, so the
// path from the page up to the root is added to every link here, the way the
// theme completes the links of the search results: it writes the path up to
// the directory of the version into the root element of the page.
document.addEventListener("DOMContentLoaded", () => {
  // `./` for a page at the top level of a version, one more `../` per level below
  const contentRoot = document.documentElement.dataset.content_root.replace(/^\.\//, "");
  // and one more level up to the root of the site
  const root = `${contentRoot}../`;

  const makeRelativeToPage = (link) => {
    link.href = `${root}${link.getAttribute("href")}`;
  };

  // the theme adds the links once it has loaded versions.json, which is after this
  const observe = (container) =>
    new MutationObserver((records) => {
      records.forEach((record) =>
        record.addedNodes.forEach((node) => {
          // the button that dismisses the banner is a link without an address
          if (node.tagName === "A" && node.hasAttribute("href")) makeRelativeToPage(node);
        })
      );
    }).observe(container, { childList: true, subtree: true });

  document.querySelectorAll(".version-switcher__menu, #bd-header-version-warning").forEach((container) => {
    container.querySelectorAll("a[href]").forEach(makeRelativeToPage);
    observe(container);
  });
});
