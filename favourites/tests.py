import json
from django.contrib.auth.models import User
from django.test import TestCase


class FavouritesTests(TestCase):
    def setUp(self):
        self.user_a = User.objects.create_user(username='user_a', email='a@example.com', password='Password123!')
        self.user_b = User.objects.create_user(username='user_b', email='b@example.com', password='Password123!')

    def test_guest_returns_401(self):
        resp = self.client.get('/api/favourites/')
        self.assertEqual(resp.status_code, 401)
        self.assertIn('login_url', resp.json())

    def test_add_duplicate_limit_remove_reorder_and_isolation(self):
        self.client.force_login(self.user_a)

        # Add
        r1 = self.client.post('/api/favourites/', data=json.dumps({'name': 'Chennai', 'country': 'IN'}), content_type='application/json')
        self.assertEqual(r1.status_code, 200)
        self.assertTrue(r1.json()['created'])

        # Duplicate is idempotent
        r2 = self.client.post('/api/favourites/', data=json.dumps({'name': 'chennai', 'country': 'IN'}), content_type='application/json')
        self.assertEqual(r2.status_code, 200)
        self.assertFalse(r2.json()['created'])

        # Add second & reorder
        r3 = self.client.post('/api/favourites/', data=json.dumps({'name': 'Mumbai', 'country': 'IN'}), content_type='application/json')
        id1 = r1.json()['id']
        id2 = r3.json()['id']
        ro = self.client.post('/api/favourites/reorder/', data=json.dumps({'ids': [id2, id1]}), content_type='application/json')
        self.assertEqual(ro.status_code, 200)
        self.assertEqual([x['id'] for x in ro.json()['favourites']], [id2, id1])

        # Deprecated /api/favorites/ alias works
        ralias = self.client.get('/api/favorites/')
        self.assertEqual(ralias.status_code, 200)
        self.assertEqual(len(ralias.json()['favorites']), 2)

        # User B cannot see or delete User A's item
        self.client.force_login(self.user_b)
        self.assertEqual(len(self.client.get('/api/favourites/').json()['favourites']), 0)
        rdel_b = self.client.delete(f'/api/favourites/{id1}/')
        self.assertEqual(rdel_b.status_code, 404)

        # User A can delete
        self.client.force_login(self.user_a)
        rdel_a = self.client.delete(f'/api/favourites/{id1}/')
        self.assertEqual(rdel_a.status_code, 200)

        # Limit 20
        for i in range(19):
            resp = self.client.post('/api/favourites/', data=json.dumps({'name': f'City{i}'}), content_type='application/json')
            self.assertEqual(resp.status_code, 200)
        r_over = self.client.post('/api/favourites/', data=json.dumps({'name': 'CityOver'}), content_type='application/json')
        self.assertEqual(r_over.status_code, 400)

    def test_import_local(self):
        self.client.force_login(self.user_a)
        resp = self.client.post(
            '/api/favourites/import/',
            data=json.dumps({'items': [{'name': 'Delhi', 'country': 'IN'}, 'Pune']}),
            content_type='application/json',
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()['added'], 2)
