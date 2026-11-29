"""
weatherapp/tests_map.py  –  Tests for interactive India weather Folium map
================================================================================
Run with: python manage.py test weatherapp.tests_map
"""

from unittest.mock import patch, MagicMock

from django.test import TestCase, Client
from django.contrib.auth.models import User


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

    def test_map_returns_401_for_anonymous_user(self):
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 401)
        self.assertIn(b'Sign in', resp.content)

    @patch('weatherapp.views.requests.get')
    def test_map_returns_200_for_authenticated_user(self, mock_get):
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'folium', resp.content.lower())

    @patch('weatherapp.views.requests.get')
    def test_map_contains_esri_tiles_and_attribution(self, mock_get):
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        content = resp.content.decode('utf-8', errors='ignore')
        self.assertIn('World_Topo_Map', content)
        self.assertIn('Esri', content)

    @patch('weatherapp.views.requests.get')
    def test_map_contains_tooltips_and_popups(self, mock_get):
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        content = resp.content.decode('utf-8', errors='ignore')
        self.assertIn('Open full forecast', content)
        self.assertIn('Feels like', content)

    @patch('weatherapp.views.requests.get')
    def test_city_highlight_parameter(self, mock_get):
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/?city=Delhi')
        self.assertEqual(resp.status_code, 200)
        content = resp.content.decode('utf-8', errors='ignore')
        self.assertIn('0 0 18px 6px rgba(249,115,22,0.9)', content)

    @patch('weatherapp.views.requests.get')
    def test_map_handles_all_weather_calls_failing(self, mock_get):
        mock_get.side_effect = Exception("Weather network error")
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 502)
        self.assertIn(b'Weather Map Unavailable', resp.content)

    @patch('weatherapp.views.requests.get')
    def test_map_html_does_not_contain_api_key(self, mock_get):
        import os
        mock_get.return_value = _make_owm_city_resp()
        self.client.force_login(self.user)
        resp = self.client.get('/api/map/')
        self.assertEqual(resp.status_code, 200)
        api_key = os.environ.get('OPENWEATHER_API_KEY', '')
        if api_key and len(api_key) > 8:
            self.assertNotIn(api_key.encode(), resp.content)
