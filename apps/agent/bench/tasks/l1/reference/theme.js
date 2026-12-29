// Тема хранится в localStorage и применяется до отрисовки страницы.
(function () {
  var key = 'glina-theme';
  var apply = function (t) { document.documentElement.dataset.theme = t; };
  apply(localStorage.getItem(key) || 'light');
  document.addEventListener('DOMContentLoaded', function () {
    document.getElementById('theme-toggle').addEventListener('click', function () {
      var next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      localStorage.setItem(key, next);
      apply(next);
    });
  });
})();
