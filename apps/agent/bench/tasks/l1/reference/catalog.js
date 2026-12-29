(function () {
  var items = [];
  var filter = document.getElementById('filter');
  var search = document.getElementById('search');
  var sort = document.getElementById('sort');
  var cards = document.getElementById('cards');
  var empty = document.getElementById('empty');

  function render() {
    var q = search.value.trim().toLowerCase();
    var list = items.filter(function (p) {
      return (filter.value === 'all' || p.category === filter.value) && p.name.toLowerCase().indexOf(q) !== -1;
    });
    if (sort.value === 'price-asc') list.sort(function (a, b) { return a.price - b.price; });
    if (sort.value === 'price-desc') list.sort(function (a, b) { return b.price - a.price; });
    cards.textContent = '';
    list.forEach(function (p) {
      var li = document.createElement('li');
      li.dataset.testid = 'product-card';
      var n = document.createElement('span');
      n.dataset.testid = 'product-name';
      n.textContent = p.name;
      var c = document.createElement('span');
      c.dataset.testid = 'product-price';
      c.textContent = p.price + ' ₽';
      li.append(n, c);
      cards.append(li);
    });
    empty.hidden = list.length > 0;
  }

  fetch('products.json').then(function (r) { return r.json(); }).then(function (data) {
    items = data;
    var seen = {};
    data.forEach(function (p) {
      if (seen[p.category]) return;
      seen[p.category] = true;
      var o = document.createElement('option');
      o.value = p.category;
      o.textContent = p.category;
      filter.append(o);
    });
    render();
  });
  filter.addEventListener('change', render);
  sort.addEventListener('change', render);
  search.addEventListener('input', render);
})();
