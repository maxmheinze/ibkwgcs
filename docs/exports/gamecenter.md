# Game Center file

One `.json` file with everything the IBKW Game Center (gamecenter.ibkw.at) shows for a game:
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
