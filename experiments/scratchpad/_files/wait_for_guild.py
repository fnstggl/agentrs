"""Poll (1 request / minute, read-only) until the bot is a member of the designated guild. Exit 0 when it is."""
import json, sys, time
sys.path.insert(0, '/workspace/camlive/cam_live/src')
from cam_live.harness.discord import DiscordClient
ids = json.load(open('/root/.config/camlive/discord_ids.json'))
tok = lambda: open('/root/.config/camlive/discord_bot_token').read().strip()
c = DiscordClient("https://discord.com/api/v10", tok)
deadline = time.time() + 9 * 3600
while time.time() < deadline:
    try:
        gs = [g['id'] for g in c._request('GET', '/users/@me/guilds', route='/users/@me/guilds')]
        if ids['guild_id'] in gs:
            print('BOT_IN_GUILD', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'guild_count', len(gs))
            sys.exit(0)
    except Exception as e:
        print('poll error', type(e).__name__, str(e)[:120], flush=True)
    time.sleep(60)
print('TIMEOUT: bot still not in guild after 9h')
sys.exit(2)
