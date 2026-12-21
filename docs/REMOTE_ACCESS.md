# Cloudflare remote access

## Current mode: invitation-only registration

The owner selected `quick-invite` to replace the faulty temporary email gate.
The public login page is visible. Registration requires the locally generated
invitation code; business APIs, photos and history still require project login
and account ownership checks. Existing accounts log in without an invitation.

```json
{ "mode": "quick-invite" }
```

Run `python scripts/create_registration_invite.py` to create an invitation.
The plaintext is saved only in `local_data/cloudflare/invite_code.txt` and its
SHA-256 hash is stored in `.env` as `TONGUE_REGISTRATION_INVITE_HASH`.
The default command preserves an existing invitation; explicitly use `--rotate`
to change it, then restart the API. Rotation affects future registrations and
does not revoke existing accounts, passwords or sessions.

Share the latest mobile URL and invitation privately with invited friends.
They register with a username, password, confirmation and invitation, then log
in with their own account. The invitation may be used by multiple friends.
Do not publish it on an unrestricted page or in a public repository.

`start_remote.bat` refuses `quick-invite` publication unless the live origin
requires authentication AND reports `invite_required: true`. Stop the old
connector with `stop_remote.bat` before changing modes. A new Quick Tunnel
receives a new URL, saved in `local_data/cloudflare/mobile_url.txt`.

Local preparation is installed. The model API listens only on `127.0.0.1:8000`.
Its authentication and consent requirements remain enabled. API and image
responses use `Cache-Control: private, no-store`.

## Named Tunnel with a stable hostname

1. Add an active domain to the owner's Cloudflare account.
2. Create a remotely managed Tunnel. Use the downloaded official binary at
   `.tools/cloudflared/cloudflared.exe`.
3. Configure Cloudflare Access for the **entire hostname**, with One-time PIN
   and an explicit allowlist of invited email addresses. Do not protect only
   `/mobile`, and do not add an Everyone or Bypass policy.
4. Point the published application route to `http://127.0.0.1:8000`, with no
   path filter. Keep the origin local; router port forwarding is unnecessary.
5. Store the Tunnel token (only the token, not the install command) in
   `local_data/cloudflare/tunnel.token`. Do not put it in source code or chat.
6. Create `local_data/cloudflare/config.json` using the real hostname:

   ```json
   { "mode": "managed", "hostname": "tongue.example.com" }
   ```

7. Run `start_remote.bat`. The helper starts the local API if necessary, waits
   for model readiness, and launches the connector hidden in the background.
   Open `https://YOUR_HOSTNAME/mobile`.
8. Validate from a separate network: invited email reaches project login;
   uninvited email cannot reach `/mobile`, `/api/`, or `/uploads/`; each friend
   registers a separate project account and can use analysis and history.

## Legacy protected temporary demo (not used for this project)

Cloudflared 2026.10.4 supports protected Quick Tunnels, but an open upstream
session-expiry issue can block form POSTs soon after email verification:
https://github.com/cloudflare/cloudflared/issues/1752 . The owner chose the
invitation-based mode above after encountering this behavior. This legacy
email mode is retained for compatibility, not recommended here.
The URL changes after
each restart and has no production availability guarantee. Create the local
configuration with **actual invited addresses**, then use the same launcher:

```json
{ "mode": "quick", "allowedEmails": ["owner@example.com", "friend@example.com"] }
```

The current address is saved in `local_data/cloudflare/mobile_url.txt` and is
printed after the connector confirms a connection. Each run has a separate
log file; its path is recorded in `local_data/cloudflare/runtime.json`.
The legacy `quick` mode never falls back to an unrestricted Quick Tunnel when
no emails are set. The explicit `quick-invite` mode instead verifies the live
application's invitation requirement before publishing.

## Stop and operating limits

Run `stop_remote.bat` to stop only the recorded project Tunnel. The local model
service remains running. Both the computer and API must be running for remote
analysis. A connector installed as a Windows system service requires elevated
permissions; the prepared user-level launcher does not.

The executable, configuration, token, logs, and PID metadata are ignored by
Git. The launcher disables Uvicorn request access logs to avoid recording JWTs
used in image query strings; application error/model logs remain enabled.
Photo traffic passes through Cloudflare's proxy before reaching this computer.

Official references:

- https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/get-started/create-remote-tunnel/
- https://developers.cloudflare.com/cloudflare-one/integrations/identity-providers/one-time-pin/
- https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/
