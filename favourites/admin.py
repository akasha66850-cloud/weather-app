from django.contrib import admin
from .models import FavoriteCity


@admin.register(FavoriteCity)
class FavoriteCityAdmin(admin.ModelAdmin):
    list_display = ('user', 'name', 'country', 'position', 'created_at')
    search_fields = ('user__email', 'user__username', 'name')
    ordering = ('user', 'position', '-created_at')
