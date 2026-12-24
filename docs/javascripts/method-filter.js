// Python package class pages: the filter over the Methods list, and opening a collapsed section
// when a link points into it. Without JavaScript the sections still open by hand and every method
// is shown.
(function () {
  function openTarget() {
    var id = decodeURIComponent(location.hash.slice(1));
    var target = id && document.getElementById(id);
    var section = target && target.closest("details.tb-section");
    if (section && !section.open) {
      section.open = true;
      target.scrollIntoView();
    }
  }

  function setUp() {
    document.querySelectorAll(".tb-filter").forEach(function (bar) {
      var list = bar.closest(".tb-methods");
      var buttons = bar.querySelectorAll("button[data-filter]");
      buttons.forEach(function (button) {
        button.addEventListener("click", function () {
          var group = button.dataset.filter;
          buttons.forEach(function (b) {
            b.setAttribute("aria-pressed", String(b === button));
          });
          list.querySelectorAll(".tb-method").forEach(function (method) {
            method.hidden = group !== "all" && method.dataset.group !== group;
          });
        });
      });
      bar.hidden = false;
    });
    openTarget();
  }

  window.addEventListener("hashchange", openTarget);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", setUp);
  } else {
    setUp();
  }
})();
