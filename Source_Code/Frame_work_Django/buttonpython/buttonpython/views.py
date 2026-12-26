from django.shortcuts import render
from django.conf import settings


def index(request):
    return render(
        request,
        'home.html',
        {'dashboard_url': settings.DASHBOARD_URL},
    )
