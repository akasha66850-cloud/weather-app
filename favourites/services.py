import difflib
import re
from django.db import transaction
from .models import FavoriteCity

MAX_FAVOURITES = 20


def _norm_city(name):
    return re.sub(r'([a-z])\1+', r'\1', re.sub(r'[^a-z0-9]', '', (name or '').lower()))


def _is_similar_city(a, b):
    na, nb = _norm_city(a), _norm_city(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if any(ch.isdigit() for ch in na) or any(ch.isdigit() for ch in nb):
        return False
    return difflib.SequenceMatcher(None, na, nb).ratio() >= 0.85


def _validate_coords(lat, lon):
    if lat is not None:
        lat = float(lat)
        if not (-90.0 <= lat <= 90.0):
            raise ValueError('lat must be between -90 and 90')
    if lon is not None:
        lon = float(lon)
        if not (-180.0 <= lon <= 180.0):
            raise ValueError('lon must be between -180 and 180')
    return lat, lon


def list_favourites(user):
    return list(
        FavoriteCity.objects.filter(user=user)
        .order_by('position', '-created_at')
        .values('id', 'name', 'country', 'lat', 'lon', 'position')
    )


def add_favourite(user, name, country='', lat=None, lon=None):
    clean_name = (name or '').strip()[:100]
    clean_country = (country or '').strip()[:10]
    if not clean_name:
        raise ValueError('City name is required')
    lat, lon = _validate_coords(lat, lon)

    existing = FavoriteCity.objects.filter(
        user=user, name__iexact=clean_name, country__iexact=clean_country
    ).first()
    if not existing:
        for fav_item in FavoriteCity.objects.filter(user=user):
            if _is_similar_city(fav_item.name, clean_name):
                existing = fav_item
                break
    if existing:
        return existing, False

    if FavoriteCity.objects.filter(user=user).count() >= MAX_FAVOURITES:
        raise ValueError(f'Maximum of {MAX_FAVOURITES} favourites reached')

    next_pos = FavoriteCity.objects.filter(user=user).count()
    fav = FavoriteCity.objects.create(
        user=user,
        name=clean_name,
        country=clean_country,
        lat=lat,
        lon=lon,
        position=next_pos,
    )
    return fav, True


def remove_favourite(user, fav_id):
    deleted, _ = FavoriteCity.objects.filter(user=user, id=fav_id).delete()
    return deleted > 0


@transaction.atomic
def reorder(user, ids):
    if not isinstance(ids, list):
        raise ValueError('ids must be a list')
    owned = {f.id: f for f in FavoriteCity.objects.filter(user=user)}
    pos = 0
    for fid in ids:
        if fid in owned:
            obj = owned.pop(fid)
            obj.position = pos
            obj.save(update_fields=['position'])
            pos += 1
    for obj in owned.values():
        obj.position = pos
        obj.save(update_fields=['position'])
        pos += 1


def import_local(user, items):
    if not isinstance(items, list):
        raise ValueError('items must be a list')
    added = 0
    for item in items:
        if isinstance(item, str):
            name, country, lat, lon = item, '', None, None
        elif isinstance(item, dict):
            name = item.get('name') or item.get('city') or ''
            country = item.get('country') or ''
            lat = item.get('lat')
            lon = item.get('lon')
        else:
            continue
        try:
            _, created = add_favourite(user, name, country, lat, lon)
            if created:
                added += 1
        except ValueError:
            break
    return added
