# Share graphics

Images for social media and the team chat, in the team colors (or neutral gray), English and
German.

| Card set | |
|---|---|
| Running per line | Distance and top speed per player of a line |
| Shifts per line | Shifts and time played per player of a line |
| Heatmaps per line | Where each player of the line was |
| Passes per line | Passes and receptions within the line (ball data) |
| Ball | Possession, passes per team, pass map |
| Shots | Shots per team, shot map, shooters, goalie |
| Team heatmaps | Both teams |
| Heatmap per player | One card per player |
| Game card | Result and key numbers of the game |

Sets without data (e.g. shots not tagged, no ball data) are skipped.

## GUI

**Media export → Share graphics**

| Option | |
|---|---|
| Cards | the sets above (all ticked at first) |
| Format | *Square* (2160×2160), *Instagram 4:5* (2160×2700) |
| Language | EN, DE |
| Look | *As set for the game*, *Team*, *Neutral* |
| Subtitle | the game line under the title (default "<us> – <them> <score>") |
| Footer | a line at the bottom, e.g. a hashtag |
| Highlight players | numbers drawn with a white ring, e.g. `17 23` |

**Save to** a folder, **Export**: one PNG per card, language and format
(`<set>_<what>_<language>_<format>.png`).

## CLI

```bash
gcs export-media <game> graphics ~/Desktop/cards
gcs export-media <game> graphics ~/Desktop/cards sets='["shifts","running"]' languages='["de"]' formats='["insta"]' highlight='["17"]'
```

Options: `sets` (`running`, `shifts`, `heatmaps`, `passes`, `ball`, `shots`, `heat`,
`heat_players`, `game`), `formats` (`square`, `insta`), `languages` (`en`, `de`), `look`
(`team`, `neutral`), `subtitle`, `footer`, `highlight`, `lines` (e.g. `["line1"]`).
