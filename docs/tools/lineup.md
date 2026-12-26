# Lineup (you)

Which numbers play in which line, and the goalies. Shifts, line statistics, share cards per
line and the identification (who can be on the rink at all) use it.

## GUI

**Tools → Lineup → Open**

- One row per line; columns **G** (goalie), **LW**, **C**, **RW**, **LD**, **RD**.
- Type jersey numbers. Several numbers in one slot, separated by spaces (e.g. a forward who
  switches with another).
- **Rotation** (tick box): a row for players who change between lines; it is not counted as a
  line of its own.
- **+ Line** adds a row, the bin removes one.
- Below: the roster from the [match record](match-record.md) with numbers and names, to type from.
- **Save**.

Goalies go into the **G** column (one per row is enough); they are counted as goalies in the
shifts and shot statistics.

The columns follow the mode of play (**Game settings → [Rink and play](../settings.md#rink-and-play)**):
5 + goalie: G, LW, C, RW, LD, RD; 4 on 4 without goalies: LW, RW, LD, RD; 3 + goalie: G, C, LD,
RD. Slots a saved lineup already uses stay visible.

## CLI

No command: the lineup is edited in the app window. The file can be copied from a similar game
(`setup/lineup.json` in the game folder) and changed in a text editor:

```json
{"lines": [{"G": "1", "LW": "17", "C": "9", "RW": "23", "LD": "4", "RD": "61"},
           {"G": "30", "LW": "11", "C": ["7", "8"], "RW": "19", "LD": "2", "RD": "44"},
           {"name": "Rotation", "extra": true, "C": "14"}]}
```

## Files

`setup/lineup.json`
