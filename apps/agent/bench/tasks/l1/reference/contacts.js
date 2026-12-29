(function () {
  var form = document.getElementById('form');
  form.addEventListener('submit', function (e) {
    e.preventDefault();
    var name = document.getElementById('name').value.trim();
    var email = document.getElementById('email').value.trim();
    var message = document.getElementById('message').value.trim();
    var ok = name && message && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
    document.getElementById('error').hidden = !!ok;
    document.getElementById('success').hidden = !ok;
  });
})();
