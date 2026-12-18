(function() {
  var items = [];
  var currentCity = new URLSearchParams(window.location.search).get('city') || 'Chennai';

  function getCookie(name) {
    var m = document.cookie.match(new RegExp('(^|;\\s*)' + name + '=([^;]*)'));
    return m ? decodeURIComponent(m[2]) : '';
  }

  function isSaved(city) {
    var c = (city || '').trim().toLowerCase();
    return items.some(function(it) { return (it.name || '').toLowerCase() === c; });
  }

  function syncStarAndAddBtn() {
    var addBtn = document.getElementById('fav-add-btn') || document.getElementById('add-fav-btn');
    var saved = isSaved(currentCity);
    if (addBtn) {
      addBtn.disabled = saved;
      addBtn.textContent = saved ? (currentCity + ' saved') : ('Add ' + currentCity);
    }
  }

  function renderGrid() {
    var grid = document.getElementById('fav-grid') || document.getElementById('fav-list');
    var empty = document.getElementById('fav-empty');
    if (!grid) return;
    grid.innerHTML = '';
    if (!items.length) {
      if (empty) empty.classList.remove('hidden');
      syncStarAndAddBtn();
      return;
    }
    if (empty) empty.classList.add('hidden');
    items.forEach(function(it, idx) {
      var card = document.createElement('div');
      card.className = 'card';
      var title = document.createElement('h3');
      title.textContent = it.name + (it.country ? ', ' + it.country : '');
      var meta = document.createElement('div');
      meta.className = 'k';
      meta.textContent = 'Loading weather…';
      var actions = document.createElement('div');
      actions.className = 'row';
      actions.style.marginTop = '10px';

      var openBtn = document.createElement('a');
      openBtn.className = 'pill';
      openBtn.href = '/?city=' + encodeURIComponent(it.name) + '#dashboard';
      openBtn.textContent = 'Open';

      var rmBtn = document.createElement('button');
      rmBtn.type = 'button';
      rmBtn.className = 'pill';
      rmBtn.textContent = 'Remove';
      rmBtn.onclick = function() { remove(it.id); };

      var upBtn = document.createElement('button');
      upBtn.type = 'button';
      upBtn.className = 'pill';
      upBtn.textContent = '↑';
      upBtn.disabled = idx === 0;
      upBtn.onclick = function() { moveItem(idx, idx - 1); };

      actions.appendChild(openBtn);
      actions.appendChild(rmBtn);
      actions.appendChild(upBtn);
      card.appendChild(title);
      card.appendChild(meta);
      card.appendChild(actions);
      grid.appendChild(card);

      fetch('/api/weather/?city=' + encodeURIComponent(it.name))
        .then(function(r){ return r.json(); })
        .then(function(w){
          if (w && !w.error) {
            meta.textContent = w.temp + '°C · ' + (w.description || '');
          } else {
            meta.textContent = "Couldn't load";
          }
        })
        .catch(function(){ meta.textContent = "Couldn't load"; });
    });
    syncStarAndAddBtn();
  }

  function moveItem(from, to) {
    if (to < 0 || to >= items.length) return;
    var moved = items.splice(from, 1)[0];
    items.splice(to, 0, moved);
    renderGrid();
    fetch('/api/favourites/reorder/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
      body: JSON.stringify({ ids: items.map(function(x){ return x.id; }) })
    }).catch(function(){});
  }

  function add(city) {
    return fetch('/api/favourites/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
      body: JSON.stringify({ name: city || currentCity })
    }).then(function(r){ return r.json(); }).then(function(d) {
      if (d && d.favourites) { items = d.favourites; renderGrid(); }
      return d;
    });
  }

  function remove(id) {
    return fetch('/api/favourites/' + id + '/', {
      method: 'DELETE',
      headers: { 'X-CSRFToken': getCookie('csrftoken') }
    }).then(function(r){ return r.json(); }).then(function(d) {
      if (d && d.favourites) { items = d.favourites; renderGrid(); }
      return d;
    });
  }

  function init() {
    var addBtn = document.getElementById('fav-add-btn') || document.getElementById('add-fav-btn');
    if (addBtn) addBtn.addEventListener('click', function() { add(currentCity); });

    try {
      var localRaw = localStorage.getItem('ws_favourites');
      if (localRaw) {
        var parsed = JSON.parse(localRaw);
        if (Array.isArray(parsed) && parsed.length) {
          fetch('/api/favourites/import/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
            body: JSON.stringify({ items: parsed })
          }).then(function() { localStorage.removeItem('ws_favourites'); }).catch(function(){});
        }
      }
    } catch (e) {}

    fetch('/api/favourites/')
      .then(function(r){ return r.ok ? r.json() : { favourites: [] }; })
      .then(function(d){ items = d.favourites || []; renderGrid(); })
      .catch(function(){});
  }

  window.Favourites = { init: init, add: add, remove: remove, isSaved: isSaved };
})();
