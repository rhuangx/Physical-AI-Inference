// Open links to other websites in a new tab. Links within this site stay in the same tab.
document$.subscribe(({ body }) => {
  body.querySelectorAll(".md-content a[href]").forEach((a) => {
    if (a.host && a.host !== location.host) {
      a.target = "_blank";
      a.rel = "noopener";
    }
  });
});
