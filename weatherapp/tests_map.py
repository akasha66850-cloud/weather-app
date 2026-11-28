"""
weatherapp/tests_map.py  –  Tests for weather map, RainViewer radar, OWM tile proxy
=====================================================================================
Run with: python manage.py test weatherapp.tests_map
"""

import json
from unittest.mock import patch, MagicMock

from django.test import TestCase, Client
from django.contrib.auth.models import User


# ── Shared fixture helpers ─────────────────────────────────────────────────────

FAKE_RV_JSON = {
    "version": "2.0.1",
    "generated": 1710000000,
    "host": "https://tilecache.rainviewer.com",
    "radar": {
        "past": [
            {"time": 1709999400, "path": "/v2/radar/1709999400"},
            {"time": 1710000000, "path": "/v2/radar/1710000000"},
        ]
    },
}

FAKE_OWM_CITY = {
    "name": "Delhi",
    "sys": {"country": "IN"},
    "timezone": 19800,
    "main": {
        "temp": 30.0, "feels_like": 32.0,
        "temp_min": 27.0, "temp_max": 34.0,
        "humidity": 55, "pressure": 1010,
    },
    "weather": [{"description": "clear sky", "icon": "01d"}],
    "wind": {"speed": 3.0, "deg": 90},
    "visibility": 10000,
    "clouds": {"all": 10},
    "coord": {"lat": 28.61, "lon": 77.21},
}


def _make_owm_city_resp():
    resp = MagicMock()
    resp.status_code = 200
    resp.ok = True
    resp.json.return_value = FAKE_OWM_CITY
    resp.raise_for_status = lambda: None
    return resp


def _make_rv_resp():
    resp = MagicMock()
    resp.status_code = 200
    resp.ok = True
    resp.json.return_value = FAKE_RV_JSON
    resp.raise_for_status = lambda: None
    return resp


# ── 1. _fetch_rainviewer_frames ────────────────────────────────────────────────

class RainViewerFrameTests(TestCase):
    """Test the RainViewer frame-fetching helper."""

    def setUp(self):
        from django.core.cache import cache
        cache.clear()

    @patch('weatherapp.views.requests.get')
    def test_parses_latest_path_and_host(self, mock_get):
        mock_get.return_value = _make_rv_resp()
        from weatherapp.views import _fetch_rainviewer_frames
        rv = _fetch_rainviewer_frames()
        self.assertEqual(rv['host'], 'https://tilecache.rainviewer.com')
        self.assertEqual(rv['latest_path'], '/v2/radar/1710000000')
        self.assertEqual(rv['latest_time'], 1710000000)
        self.assertEqual(len(rv['frames']), 2)
        self.assertIsNone(rv['error'])

    @patch('weatherapp.views.requests.get')
    def test_tile_url_built_correctly(self, mock_get):
        mock_get.return_value = _make_rv_resp()
        from weatherapp.views import _fetch_rainviewer_frames, _rv_tile_url
        rv = _fetch_rainviewer_frames()
        url = _rv_tile_url(rv['host'], rv['latest_path'])
        # Must follow format {host}{path}/256/{z}/{x}/{y}/2/1_1.png
        self.assertIn('tilecache.rainviewer.com', url)
        self.assertIn('/v2/radar/1710000000', url)
        self.assertIn('/256/', url)
        self.assertIn('/2/1_1.png', url)
        self.assertIn('{z}', url)
        self.assertIn('{x}', url)
        self.assertIn('{y}', url)

    @patch('weatherapp.views.requests.get', side_effect=Exception("network down"))
    def test_returns_error_gracefully_when_unreachable(self, mock_get):
        from weatherapp.views import _fetch_rainviewer_frames
        rv = _fetch_rainviewer_frames()
        self.assertIsNotNone(rv['error'])
        self.assertEqual(rv['frames'], [])
        self.assertIsNone(rv['latest_path'])

    @patch('weatherapp.views.requests.get')
    def test_results_cached(self, mock_get):
        mock_get.return_value = _make_rv_resp()
        from weatherapp.views import _fetch_rainviewer_frames
        _fetch_rainviewer_frames()
        _fetch_rainviewer_frames()
        # Should only call requests.get once (cached after first call)
        self.assertEqual(mock_get.call_count, 1)


# ── 2. weather_map renders correctly ──────────────────────────────────────────

class WeatherMapViewTests(TestCase):

    def setUp(self):
        from django.core.cache import cache
        cache.clear()
        self.user = User.objects.create_user(
            username='mapuser@example.com',
            email='mapuser@example.com',
            password='testpass123'
        )
        self.client = Client()

    def _mock_get_side_effect(self, url, **kwargs):
        if 'rainviewer.com' in url:
            return _make_rv_resp()
        # OWM city weather
        return _make_owm_city_resp()

    @patch('weatherapp.views.requests.get')
    def test_map_returns_200_for_authenticated_user(self, mock_get):
        mock_get.side_effect = self._mock_get_side_effect
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'folium', resp.content.lower())

    def test_map_returns_401_for_anonymous_user(self):
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 401)
        self.assertIn(b'Sign in', resp.content)

    @patch('weatherapp.views.requests.get')
    def test_map_renders_when_rainviewer_fails(self, mock_get):
        """Map must still render (HTTP 200) even when RainViewer is unreachable."""
        def side_effect(url, **kwargs):
            if 'rainviewer.com' in url:
                raise Exception("RainViewer down")
            return _make_owm_city_resp()
        mock_get.side_effect = side_effect
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        # Page should mention radar unavailable notice
        self.assertIn(b'Radar temporarily unavailable', resp.content)

    @patch('weatherapp.views.requests.get')
    def test_map_html_does_not_contain_api_key(self, mock_get):
        """The rendered /api/map/ HTML must NEVER expose OPENWEATHER_API_KEY."""
        import os
        mock_get.side_effect = self._mock_get_side_effect
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        api_key = os.environ.get('OPENWEATHER_API_KEY', '')
        if api_key and len(api_key) > 8:
            self.assertNotIn(api_key.encode(), resp.content)

    @patch('weatherapp.views.requests.get')
    def test_map_contains_layer_control(self, mock_get):
        mock_get.side_effect = self._mock_get_side_effect
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        # Folium renders LayerControl as a 'layer_control' JS variable
        self.assertIn(b'layer_control', resp.content)

    @patch('weatherapp.views.requests.get')
    def test_map_contains_city_markers(self, mock_get):
        mock_get.side_effect = self._mock_get_side_effect
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        # Delhi should appear (it's in MAP_CITIES and our fake OWM always returns Delhi)
        content = resp.content.decode('utf-8', errors='ignore')
        # city bubble markers use DivIcon with Open full forecast link
        self.assertIn('Open full forecast', content)

    @patch('weatherapp.views.requests.get')
    def test_radar_animation_js_present(self, mock_get):
        mock_get.side_effect = self._mock_get_side_effect
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        content = resp.content.decode('utf-8', errors='ignore')
        # Animation control JS should be injected
        self.assertIn('rv-play-btn', content)
        self.assertIn('rv-slider', content)
        self.assertIn('rv-time-label', content)

    @patch('weatherapp.views.requests.get')
    def test_legend_present(self, mock_get):
        mock_get.side_effect = self._mock_get_side_effect
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        content = resp.content.decode('utf-8', errors='ignore')
        self.assertIn('Radar intensity', content)
        self.assertIn('RainViewer', content)


# ── 3. OWM tile proxy ─────────────────────────────────────────────────────────

class OWMTileProxyTests(TestCase):

    def setUp(self):
        from django.core.cache import cache
        cache.clear()
        self.user = User.objects.create_user(
            username='tileuser@example.com',
            email='tileuser@example.com',
            password='testpass123'
        )
        self.client = Client()

    def _fake_tile_png(self):
        # Minimal valid 1x1 PNG bytes
        return (
            b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
            b'\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02'
            b'\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx'
            b'\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N'
            b'\x00\x00\x00\x00IEND\xaeB`\x82'
        )

    def test_anonymous_user_gets_401(self):
        resp = self.client.get('/api/map/tiles/precipitation_new/5/23/14.png')
        self.assertEqual(resp.status_code, 401)

    def test_invalid_layer_returns_404(self):
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/tiles/evil_layer/5/23/14.png')
        self.assertEqual(resp.status_code, 404)

    def test_valid_layers_accepted(self):
        """All 5 allowed layers should be accepted (not 404 on layer check)."""
        self.client.force_login(self.user)
        allowed = ['precipitation_new', 'clouds_new', 'wind_new', 'temp_new', 'pressure_new']
        for layer in allowed:
            with patch('weatherapp.views.requests.get') as mock_get:
                mock_resp = MagicMock()
                mock_resp.ok = True
                mock_resp.content = self._fake_tile_png()
                mock_get.return_value = mock_resp
                resp = self.client.get(f'/api/map/tiles/{layer}/5/23/14.png')
                self.assertIn(resp.status_code, (200, 429),
                              f"Layer {layer} returned unexpected {resp.status_code}")

    @patch('weatherapp.views.requests.get')
    def test_valid_tile_returns_png(self, mock_get):
        self.client.force_login(self.user)
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.content = self._fake_tile_png()
        mock_get.return_value = mock_resp
        resp = self.client.get('/api/map/tiles/precipitation_new/5/23/14.png')
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp['Content-Type'], 'image/png')

    @patch('weatherapp.views.requests.get')
    def test_api_key_not_in_proxied_response(self, mock_get):
        """The PNG response body must not contain the API key string."""
        import os
        self.client.force_login(self.user)
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.content = self._fake_tile_png()
        mock_get.return_value = mock_resp
        resp = self.client.get('/api/map/tiles/precipitation_new/5/23/14.png')
        api_key = os.environ.get('OPENWEATHER_API_KEY', '')
        if api_key and len(api_key) > 8:
            self.assertNotIn(api_key.encode(), resp.content)
        # Also verify the API key was used in the upstream call (server-side)
        call_url = mock_get.call_args[0][0]
        self.assertIn('appid=', call_url)

    def test_z_out_of_range_returns_404(self):
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/tiles/precipitation_new/99/0/0.png')
        self.assertEqual(resp.status_code, 404)

    def test_x_out_of_range_returns_404(self):
        self.client.force_login(self.user)
        # At z=5 there are 32 tiles (0-31); x=999 is out of range
        resp = self.client.get('/api/map/tiles/precipitation_new/5/999/14.png')
        self.assertEqual(resp.status_code, 404)

    def test_y_out_of_range_returns_404(self):
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/tiles/precipitation_new/5/23/999.png')
        self.assertEqual(resp.status_code, 404)

    def test_negative_z_returns_404(self):
        # Django URL int converter rejects negative ints — will get 404 from router
        resp = self.client.get('/api/map/tiles/precipitation_new/-1/0/0.png')
        self.assertEqual(resp.status_code, 404)
