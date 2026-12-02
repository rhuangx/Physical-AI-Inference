// Open every link in the page content in a new tab, except jumps within the same page.
document$.subscribe(({ body }) => {
  body.querySelectorAll(".md-content a[href]").forEach((a) => {
    if (a.getAttribute("href").startsWith("#")) return;
    a.target = "_blank";
    a.rel = "noopener";
  });
});
