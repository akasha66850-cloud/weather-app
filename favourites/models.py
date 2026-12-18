from django.contrib.auth.models import User
from django.db import models


class FavoriteCity(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='favourite_cities')
    name = models.CharField(max_length=100)
    country = models.CharField(max_length=10, blank=True, default='')
    lat = models.FloatField(null=True, blank=True)
    lon = models.FloatField(null=True, blank=True)
    position = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['position', '-created_at']
        verbose_name_plural = 'Favorite Cities'
        constraints = [
            models.UniqueConstraint(
                fields=['user', 'name', 'country'],
                name='uniq_fav_user_name_country',
            )
        ]

    def __str__(self):
        return f"{self.user.email or self.user.username} - {self.name}"
