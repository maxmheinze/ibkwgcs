# Game Center file and site

One `.json` file with everything a Game Center with an edit server (such as IBKW's gamecenter.ibkw.at) shows for a game:
the result, the events (goals, penalties, shots), shifts and time played, distances, the
tactics board positions, heatmaps, shots with expected goals, momentum, ball possession and
passes, and the link to the full-game video on YouTube. Optional parts (shots, ball, momentum)
are included when the game has them.

## GUI

**Media export → Game Center file**

| Option | |
|---|---|
| YouTube link or id | the full-game video; empty = the one in the game settings |

**Save to** a `.json` file, **Export**. Then upload it on the Game Center: sign in as an editor,
open the edit mode, upload the file.

## CLI

```bash
gcs export-media <game> gamecenter ~/Desktop/mygame.json youtube=https://youtu.be/abc123
```

The file's name is the game's Game Center id (Game settings › Game, empty = `<our short>_<their
short>_<date>`). Uploading a file with an id that is already there replaces that game.

## Game Center site

Your own Game Center, without a server: a folder with the page and the data of your games that
any web space can serve (GitHub Pages, Netlify, the club website). Neutral design, your team's
name and color (Game settings › Teams) from the data; no login, no edit mode, no markers. The
full-game video comes from YouTube (set the link in the game settings or here).

### GUI

**Media export → Game Center site**, same option as above. **Save to** a folder (the site
folder), **Export**. Export every game into the same folder: a game is added, or replaced when
exported again. Competition and season come from the match record. Then upload the whole folder.

To look at it on your computer first (it needs a web server, opening `index.html` as a file
does not work):

```bash
python3 -m http.server -d ~/Desktop/gamecenter 8000     # then open http://localhost:8000
```

### CLI

```bash
gcs export-media <game> gc_site ~/Desktop/gamecenter youtube=https://youtu.be/abc123
```

### Files in the site folder

`index.html`, `app.js` (replaced by every export with this version's page), `data/games.json`,
`data/competitions.json`, `data/<id>.json`, `data/<id>_summary.json`. To remove a game, delete its
two files and its entry in `data/games.json`.
