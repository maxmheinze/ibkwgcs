# Play periods (you)

Where each period starts and ends in the video. Detection, tracking and every statistic only
look inside the periods; warm-up, breaks and the time after the game are skipped.

## GUI

**Tools → Play periods → Open**

1. Play or scrub the video to the face-off of period 1 (a few seconds before is fine).
2. **Period starts here**.
3. Go to the final whistle of the period (a few seconds after is fine), **Period ends here**.
4. The same for each period. The table lists them; click a time to jump there, the bin removes a
   period.
5. **Save**.

Keys: **Space** play / pause, **← →** 1 s, **, .** one frame.

Overtime or a penalty shootout: mark it as one more period.

## CLI

No command (choosing moments in the video).

## Files

`setup/periods.json`
