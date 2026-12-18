import json
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST, require_http_methods
from accounts.security import api_login_required
from . import services


@require_GET
def favourites_page(request):
    return render(request, 'favourites/favourites.html')


@require_http_methods(['GET', 'POST'])
@api_login_required
def favourites_list_create(request):
    if request.method == 'GET':
        items = services.list_favourites(request.user)
        return JsonResponse({'favourites': items, 'favorites': items})

    try:
        body = json.loads(request.body or '{}')
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)

    name = body.get('name') or body.get('city') or ''
    country = body.get('country') or ''
    lat = body.get('lat')
    lon = body.get('lon')
    try:
        fav, created = services.add_favourite(request.user, name, country, lat, lon)
    except ValueError as e:
        return JsonResponse({'error': str(e)}, status=400)

    items = services.list_favourites(request.user)
    return JsonResponse({
        'id': fav.id,
        'name': fav.name,
        'country': fav.country,
        'position': fav.position,
        'created': created,
        'favourites': items,
        'favorites': items,
    }, status=200)


@require_http_methods(['DELETE'])
@api_login_required
def favourites_delete(request, fav_id):
    if not services.remove_favourite(request.user, fav_id):
        return JsonResponse({'error': 'Not found'}, status=404)
    items = services.list_favourites(request.user)
    return JsonResponse({'deleted': True, 'favourites': items, 'favorites': items})


@require_POST
@api_login_required
def favourites_reorder(request):
    try:
        body = json.loads(request.body or '{}')
        services.reorder(request.user, body.get('ids', []))
    except (json.JSONDecodeError, ValueError) as e:
        return JsonResponse({'error': str(e)}, status=400)
    return JsonResponse({'favourites': services.list_favourites(request.user)})


@require_POST
@api_login_required
def favourites_import(request):
    try:
        body = json.loads(request.body or '{}')
        added = services.import_local(request.user, body.get('items', []))
    except (json.JSONDecodeError, ValueError) as e:
        return JsonResponse({'error': str(e)}, status=400)
    return JsonResponse({'added': added, 'favourites': services.list_favourites(request.user)})
