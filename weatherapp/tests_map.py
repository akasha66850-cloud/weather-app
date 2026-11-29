"""
weatherapp/tests_map.py  –  Tests for temperature heat map, DivIcon badges, OWM temp tile proxy
==================================================================================================
Run with: python manage.py test weatherapp.tests_map
"""

from unittest.mock import patch, MagicMock

from django.test import TestCase, Client
from django.contrib.auth.models import User

from weatherapp.views import _TRANSPARENT_1X1_PNG


# ── Shared fixture helpers ─────────────────────────────────────────────────────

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


# ── 1. Temperature Heat Map View Tests ────────────────────────────────────────

class TemperatureHeatMapViewTests(TestCase):

    def setUp(self):
        from django.core.cache import cache
        cache.clear()
        self.user = User.objects.create_user(
            username='mapuser@example.com',
            email='mapuser@example.com',
            password='testpass123'
        )
        self.client = Client()

    @patch('weatherapp.views.requests.get')
    def test_map_returns_200_for_authenticated_user(self, mock_get):
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'folium', resp.content.lower())

    def test_map_returns_401_for_anonymous_user(self):
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 401)
        self.assertIn(b'Sign in', resp.content)

    @patch('weatherapp.views.requests.get')
    def test_map_contains_no_tooltip_or_popup_markup(self, mock_get):
        """Map must NOT have any Folium tooltips or popups (NO hover or click boxes)."""
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        content = resp.content.decode('utf-8', errors='ignore')

        # Check absence of folium tooltip and popup JS/HTML constructions
        self.assertNotIn('.bindTooltip(', content)
        self.assertNotIn('.bindPopup(', content)
        self.assertNotIn('folium-tooltip', content.lower())
        self.assertNotIn('Open full forecast', content)

    @patch('weatherapp.views.requests.get')
    def test_map_html_does_not_contain_api_key(self, mock_get):
        """The rendered /api/map/ HTML must NEVER expose OPENWEATHER_API_KEY."""
        import os
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        api_key = os.environ.get('OPENWEATHER_API_KEY', '')
        if api_key and len(api_key) > 8:
            self.assertNotIn(api_key.encode(), resp.content)

    @patch('weatherapp.views.requests.get')
    def test_map_renders_with_temperature_badges_and_city_labels(self, mock_get):
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        content = resp.content.decode('utf-8', errors='ignore')

        # City labels and degree badges
        self.assertIn('Delhi', content)
        self.assertIn('30°', content)
        # CartoDB Positron base tile check
        self.assertIn('basemaps.cartocdn.com', content)

    @patch('weatherapp.views.requests.get')
    def test_map_renders_when_weather_calls_fail_for_some_cities(self, mock_get):
        """Map must still render when city weather fetching throws exceptions."""
        mock_get.side_effect = Exception("Weather network error")
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'Temperature Heat Map', resp.content)

    @patch('weatherapp.views.requests.get')
    def test_map_legend_present(self, mock_get):
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        content = resp.content.decode('utf-8', errors='ignore')
        self.assertIn('Temperature Heat Map', content)
        self.assertIn('temp-map-legend', content)
        self.assertIn('linear-gradient', content)

    @patch('weatherapp.views.requests.get')
    def test_city_highlight_parameter(self, mock_get):
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/?city=Delhi')
        self.assertEqual(resp.status_code, 200)
        content = resp.content.decode('utf-8', errors='ignore')
        # Thicker orange border for selected city
        self.assertIn('3px solid #f97316', content)


# ── 2. OWM Temperature Tile Proxy Tests ───────────────────────────────────────

class OWMTempTileProxyTests(TestCase):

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
        return (
            b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
            b'\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02'
            b'\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx'
            b'\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N'
            b'\x00\x00\x00\x00IEND\xaeB`\x82'
        )

    def test_anonymous_user_gets_401(self):
        resp = self.client.get('/api/map/tiles/temp/5/23/14.png')
        self.assertEqual(resp.status_code, 401)

    @patch('weatherapp.views.requests.get')
    def test_valid_temp_tile_returns_png(self, mock_get):
        self.client.force_login(self.user)
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.content = self._fake_tile_png()
        mock_get.return_value = mock_resp
        resp = self.client.get('/api/map/tiles/temp/5/23/14.png')
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp['Content-Type'], 'image/png')
        self.assertEqual(resp.content, self._fake_tile_png())

    @patch('weatherapp.views.requests.get')
    def test_upstream_failure_returns_transparent_png(self, mock_get):
        """When upstream fails, proxy must return transparent PNG fallback."""
        self.client.force_login(self.user)
        mock_get.side_effect = Exception("OWM tile timeout")
        resp = self.client.get('/api/map/tiles/temp/5/23/14.png')
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp['Content-Type'], 'image/png')
        self.assertEqual(resp.content, _TRANSPARENT_1X1_PNG)

    @patch('weatherapp.views.requests.get')
    def test_api_key_not_in_proxied_response(self, mock_get):
        """The PNG response body must not contain the API key string."""
        import os
        self.client.force_login(self.user)
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.content = self._fake_tile_png()
        mock_get.return_value = mock_resp
        resp = self.client.get('/api/map/tiles/temp/5/23/14.png')
        api_key = os.environ.get('OPENWEATHER_API_KEY', '')
        if api_key and len(api_key) > 8:
            self.assertNotIn(api_key.encode(), resp.content)

    def test_z_above_12_returns_404(self):
        """Spec: Validate z (0-12)."""
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/tiles/temp/13/0/0.png')
        self.assertEqual(resp.status_code, 404)

    def test_x_out_of_range_returns_404(self):
        self.client.force_login(self.user)
        # At z=5 there are 32 tiles (0-31); x=999 is out of range
        resp = self.client.get('/api/map/tiles/temp/5/999/14.png')
        self.assertEqual(resp.status_code, 404)

    def test_y_out_of_range_returns_404(self):
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/tiles/temp/5/23/999.png')
        self.assertEqual(resp.status_code, 404)
