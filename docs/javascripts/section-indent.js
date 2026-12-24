// Python package and training parameter pages: indent the content under each heading (h2 and
// below), with a faint line down the indent. The content between one heading and the next is
// wrapped in a div.tb-indent; a heading inside a collapsible section's summary indents what follows
// the summary. A heading below h2 (a class, method, parameter or function, or a label such as
// Description) goes inside the indent too, level with its text, and consecutive entries touch so
// the line runs unbroken down a list. On a page marked nested (see overrides/main.html), the
// content under a level-3 heading, labels included, is indented one level further than the
// heading. Without JavaScript the pages read the same, unindented.
(function () {
  var HEADINGS = "h1, h2, h3, h4, h5, h6";

  // Move the nodes, which are consecutive siblings, into a new div of the given class, in place.
  function wrap(className, nodes) {
    var box = document.createElement("div");
    box.className = className;
    nodes[0].parentNode.insertBefore(box, nodes[0]);
    nodes.forEach(function (node) {
      box.appendChild(node);
    });
    return box;
  }

  function indent() {
    if (!/\/(python-reference|training-parameters)\//.test(location.pathname)) return;
    var article = document.querySelector(".md-content__inner");
    if (!article) return;
    var nested = document.querySelector('meta[name="tb-indent"][content="nested"]');
    article.querySelectorAll("h2, h3, h4, h5, h6").forEach(function (heading) {
      // On a nested page, the labels under a level-3 heading stay level with the text, inside
      // that heading's nested indent.
      if (nested && heading.matches("h4, h5, h6")) return;
      var nest = nested && heading.matches("h3");
      var stop = nest ? "h1, h2, h3" : HEADINGS;
      var anchor = heading.closest("summary") || heading;
      var run = [];
      var el = anchor.nextElementSibling;
      while (el && !el.matches(stop) && !el.querySelector(stop)) {
        run.push(el);
        el = el.nextElementSibling;
      }
      var entry = anchor === heading && heading.matches("h3, h4, h5, h6");
      if (!entry && !run.length) return;
      var box = wrap(entry ? "tb-indent tb-entry" : "tb-indent", entry ? [heading] : run);
      if (entry && run.length) {
        if (nest) box.appendChild(wrap("tb-indent", run));
        else run.forEach(function (node) { box.appendChild(node); });
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", indent);
  } else {
    indent();
  }
})();
