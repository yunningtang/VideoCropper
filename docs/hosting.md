# Hosting Zoom Child Crop on a server

The same app, on one machine that several people reach with a browser on a Mac or a
Windows PC. Nothing is installed on their computers.

What changes compared with running it locally:

- **Sign-in.** Everybody uses one shared password. Everyone who signs in sees the same
  list of videos, the same experimenter list and the same remembered faces. It is a
  tool for one lab, not a public service. A new site knows no experimenter: bring the
  list from a computer that does (Settings, "Export list" there, "Import list" here),
  or every video with two people will ask who the child is.
- **Videos come in by upload.** The "local path" box is gone; drop files or a folder on
  the page. A folder's name still becomes the batch.
- **Export is a download.** Export… builds one zip file (with a subfolder per batch if
  ticked) and the browser saves it.
- **The recordings are on the server.** Uploads, analyses and previews sit in
  `server-data/` on that machine until a video is removed. Check that your ethics
  approval and data plan allow that machine and its location before uploading anything.

## What you need

- A Linux machine with Docker that is reachable from the internet on ports 80 and 443.
  8 cores and 32 GB of memory analyse two videos at a time; a 5-minute recording takes an
  estimated 15 minutes on such a machine. Disk: about 1 GB per ten recordings
  while they are under review.
- A name for it. Without a domain of your own, `A-B-C-D.sslip.io` (the machine's public
  address with dashes) works and gets a real HTTPS certificate.

## Google Cloud, step by step

1. In the Cloud console create a project, then **Compute Engine → VM instances →
   Create instance**: machine type `e2-standard-8`, boot disk **Ubuntu 24.04 LTS**,
   100 GB balanced disk, and tick **Allow HTTP traffic** and **Allow HTTPS traffic**.
   Pick a region that your data plan allows.
2. **VPC network → IP addresses → Reserve external static address** and attach it to
   the instance, so the address (and the name below) survives a stop and start.
3. Open the instance's **SSH** button and run:

   ```
   sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 git
   git clone https://github.com/yunningtang/VideoCropper.git && cd VideoCropper
   cp .env.example .env && nano .env
   ```

   In `.env` set `ZC_PASSWORD` (long; this is the only thing between the internet and
   the recordings) and `ZC_DOMAIN` (for the address 34.123.45.67 that is
   `34-123-45-67.sslip.io`).
4. Start it:

   ```
   sudo docker compose up -d --build
   ```

   The first build takes a few minutes. Then open `https://<ZC_DOMAIN>` and sign in.
   The certificate is fetched on the first visit, which can take half a minute.

### Not paying for an idle machine

A stopped instance costs only its disk and the reserved address. To have the machine
switch itself off after an hour without use (and with nothing left to analyse):

```
sudo crontab -e
# add this line:
*/10 * * * * sh /home/<you>/VideoCropper/deploy/idle-shutdown.sh
```

Start it again with **Start** in the Cloud console; the app comes up by itself and all
videos, fixes and settings are as they were. An open browser tab that nobody touches
does not count as use.

## Day to day

| To do this | Run this in the `VideoCropper` folder |
| --- | --- |
| Update to the newest version | `git pull && sudo docker compose up -d --build` |
| See what the app printed | `sudo docker compose logs --tail 100 app` |
| Change the password | edit `.env`, then `sudo docker compose up -d` (everyone signs in again) |
| Stop it | `sudo docker compose down` |
| Wipe every recording and result | `sudo docker compose down && sudo rm -rf server-data` |

Settings in `.env`:

| Name | Meaning |
| --- | --- |
| `ZC_PASSWORD` | The shared password, at least 8 characters. |
| `ZC_DOMAIN` | The name in the browser's address bar. |
| `ZC_WORKERS` | Videos analysed at the same time. Each one uses every core: 2 for 8 cores. |
| `ZC_KEEP_DAYS` | Remove a video this many days after it was exported and not changed since. 0 keeps everything until someone clicks Remove. |

## Without Docker, or on another host

`ZC_PASSWORD=... python run.py --hosted --port 8756` runs the hosted app directly
(`ZC_WORKSPACE` chooses the data folder). It speaks plain HTTP: put a proxy that does
HTTPS in front of it, or the password and the recordings cross the network unencrypted.
Any host that runs a container with a persistent disk works the same way; hosts that
only run short requests (GitHub Pages, Vercel functions) cannot run the analysis.

## Limits

- One password for everybody, no separate accounts and no record of who did what.
- An upload that is interrupted starts over; on a slow connection upload in smaller
  groups.
- Twenty wrong passwords within ten minutes block further attempts for ten minutes.
