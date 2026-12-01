# CAM's owned public website (operator provisioning 2026-12-01)

A static file server for the publishing adapter's `static_site` destination `cam-site` (task resources
`owned_sites`): files under `/workspace/camsite/www` (owned by the executor's user `cambrowser`, which writes them
through `publish.submit`), combined-format access log `/workspace/camsite/logs/access.log` (`publish.get_analytics`).
Public by design (no token), no directory listings. On this Vast instance: container port 10100 -> public 19579.

    cp serve.py /opt/camsite/serve.py; cp camsite.sh /opt/supervisor-scripts/; chmod +x /opt/supervisor-scripts/camsite.sh
    cp camsite.conf /etc/supervisor/conf.d/; mkdir -p /workspace/camsite/{www,logs}; chown -R cambrowser /workspace/camsite/www
    supervisorctl reread && supervisorctl update

The instance has no persistent volume: the site's files are lost on recycle (republish from the run's drafts).
