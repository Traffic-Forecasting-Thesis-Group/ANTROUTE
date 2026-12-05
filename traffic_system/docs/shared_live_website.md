# One shared live website for the team

Run the collector and routing backend on one computer. Teammates in different locations open the same HTTPS link. Their browsers send routing requests to that server and receive the same current capture, model outputs, explanations, and PDF-download controls. They do not need local raw files, Python, Node.js, or provider keys to use the shared website.

The host computer needs the prepared data, configured provider keys, and an internet connection. In one terminal at the repository root, start live operation:

```powershell
python scripts/start.py --live
```

In a second terminal, start sharing:

```powershell
python scripts/share.py
```

The sharing command builds the frontend with a same-origin `/api` address, starts a loopback-only gateway, and connects it through Cloudflare. On Windows AMD64, it downloads a pinned official `cloudflared` executable into the ignored `.antroute/tools` directory if needed and verifies its SHA-256. An existing installation or explicit `--cloudflared` executable can also be used.

Send the printed `https://...trycloudflare.com` link to teammates, along with the username and password saved in the private local `.antroute/share/team_login.json` file. Their browser asks for this login before loading the website or accessing its API. The launcher generates a strong random password; it never prints that password or commits it to GitHub. The sharing server requires the credential file and does not expose an unauthenticated website or API.

Optional extra email restrictions can be added with `--allowed-email you@example.com --allowed-email teammate@example.com`, using your team's actual addresses. The team password is still required in this mode.

It is a temporary team-testing address. Keep both terminals and the computer running; stopping sharing invalidates the link, and restarting creates a different address. A fixed production address requires a named tunnel/domain or an always-on hosting arrangement. See [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/).

The tunnel exposes the built frontend and API proxy, not the development server, project source tree, or environment files. Provider keys remain in the backend's environment. The gateway does not collect provider data separately. Traffic/incident updates continue every 15 minutes and weather hourly through the existing collector. Capture timestamps remain visible; all visitors should recalculate their routes when using a newer capture.

HTTPS supports ordinary browser location permissions. Each visitor's GPS drive record, observer notes, and PDF/CSV/JSON downloads stay in that visitor's browser/device. Driving participants should each open the shared link on the device used to record their own drive. This remains a website; teammates install no mobile app.

`Ctrl+C` in the sharing terminal stops its gateway and tunnel but leaves the separate live collector running. The last generated address is also stored locally in ignored `.antroute/share/url.txt`. Tunnel logs and helper binaries are not committed to GitHub.

The original recorded dataset remains separately downloadable from the existing GitHub data release for offline analysis. Sharing a live website is different from distributing a historical dataset; it avoids periodically asking teammates to pull raw files or configure duplicate collectors.
