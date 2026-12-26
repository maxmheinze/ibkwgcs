# Label issues (you)

After the IDs are applied, the Studio looks for situations that can't be right:

| Check | Meaning |
|---|---|
| dup | One number in two places at the same time |
| speed | A number jumps faster than a person can run |
| id | The network strongly disagrees with the label |
| team | A track of ours with the opponent's jersey color, or the other way round |
| bench | One of ours on the rink while the line is on the bench (from the lineup) |

## GUI

**Tools → Label issues → Open** (the list is made when you open it after applying the IDs)

1. The video jumps to 2 s before the issue. The side shows the check, the number, when, how long
   and the tracks involved with their labels.
2. Change a label in the track's field (empty = no label, `00`, `rr`, a number) and **Save
   labels**, or **Not a problem**.
3. It moves to the next one. **‹ ›** or the table to jump.
4. **Save** at the end marks the check as done.

Most issues are a short wrong track; often one changed label fixes several.

## CLI

No command for the check. Afterwards `gcs tool <game> stats`.

## Files

`labels/issues.csv` (the list), `labels/issues_reviewed.csv` (what you decided), the changed
`labels/labels.json`; each fix is also recorded in `ids/review.json`.
