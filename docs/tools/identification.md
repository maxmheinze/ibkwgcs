# Player identification

Gives each track a proposal: our player's number, opponent (`00`) or referee / other (`rr`),
with a probability. You confirm or correct the unsure ones in [Check player IDs](check-player-ids.md).

| Step | What it does |
|---|---|
| Team colors | Groups the tracks by jersey color and names the groups (us, them, ref, unclear) |
| Training labels | Opponents, referees and goalies from the colors and the goal areas |
| Crops, numbers, thumbnails | Cuts each player out of the video, reads jersey numbers (OCR), makes thumbnails |
| Identification network | Recognizes our players by look and number (the network of *This computer*) |
| Proposal per track | One consistent proposal per track: a number at most once on the rink at a time, at most 7 of ours (with the goalie; brief excess during changes), realistic speeds, goalies in their goal area, lines from the lineup |
| Review clips | A short clip per track for the check |

Part of the [overnight run](overnight.md).

## GUI

**Tools → Player identification → Run**

### Color groups (you)

Usually named automatically (the groups of earlier games against the same opponent are
remembered). If not sure, the tool shows a pencil: **Check** opens the groups. Each group has a
color swatch, its share of all boxes and a sheet of example players (one row per group). Name
each group: *us*, *them*, *ref* (referees) or *unclear* (mixed, spectators). **Save**, then run the
tool again.

## CLI

```bash
gcs tool <game> identify
gcs run <game> identify assign review_clips      # again, e.g. after training a new network
```

Naming the color groups needs the app window.

## Files

`tracking/team_groups.json`, `tracking/team.csv`, `ids/reads.csv`, `ids/pseudo.csv`,
`ids/pred.csv`, `ids/assign.csv`; caches `crops.npy`, `thumbs/`, `review_clips/`.

## Tips

- **No identification network yet** (a new computer, your club's first game): the run continues
  and proposes players only from clear jersey-number readings; tracks without a clear reading stay
  `?`. Check the game, then train a network in
  [This computer](../this-computer.md#train-the-identification-network) and run
  *Identification network* and *Proposal per track* again for the next games.

- New players are only recognized after the network was trained with a checked game they played
  in ([This computer](../this-computer.md#train-the-identification-network)). Until then their
  tracks are proposed as somebody else or `?`; the number reading helps.
- The lineup limits the proposals to the numbers that play.
