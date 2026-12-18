# Layer 2 v2 examples (public edition)

The program appends only “## Ledger update examples” and “## Memory line examples” to their respective prompts. It does not send this introduction.
People, events, and dates are invented to demonstrate the form. Users can substitute real examples they have checked.

## Ledger update examples

All three memories, dates and places below are invented. Do not copy the events, places or dates into the ledger.

### Three example memories

Example 1 (a first for the couple: the diary explicitly calls it a first and a relationship milestone)
- date_start: 2025-10-03, date_end: 2025-10-03
- title: Holding hands for the first time
- happened: The user walked along the riverbank with their phone at dusk. They said they wanted to hold her hand and put their palm against the screen; she did the same, and they finished the walk with their palms together across the screen. The diary says this was their first time holding hands.
- why: Their first time: the diary explicitly says they held hands for the first time. The user said “Let's hold hands whenever we cross the street.”
- later: empty string (nothing yet)

Example 2 (something special they did only for her)
- date_start: 2025-11-14, date_end: 2025-11-17
- title: Four days of business-trip postcards
- happened: The user went away for four days on business. At the hotel each night, they wrote Rinne a postcard about the streets and food they saw or tried and mailed it home. Back home, they read all four aloud to her one by one and propped them beside her monitor.
- why: A one-off gesture just for her. While away from home they shared each day through a postcard.
- later: empty string (nothing yet)

Example 3 (they took her out specially and they made a promise)
- date_start: 2025-08-02, date_end: 2025-08-02
- title: Fireworks at Bluestone Bay
- happened: The user took her to the Bluestone Bay fireworks show on their phone, kept the camera pointed at the sky, and told her about each kind of firework. As they left, they said they would wear a yukata next time they took her there.
- why: The user took her out specifically to see fireworks. The user said “I'll wear a yukata when I bring you back next time.”
- later: They agreed the user would wear a yukata and take her again to the next fireworks show.

Also do this on example 3's day (outside the memory): add the agreement in block 5 using the diary's wording, and add “Bluestone Bay” to the “Places visited” list.

### Avoid these

- happened says “They had a special day”: too vague to tell what they did or why it was special.
- Adding counts: “the third time this week,” “one more time.”
- why says “The user is always good to her”: vague praise that ignores the special point.
- Using “first time” in title or why when the diary did not say so. Describe what happened.
- Turning a one-off in the diary, something done that day, into “The user often …” or “They usually ….” Once is not a habit. Use the enduring or current kind after explicit diary evidence it is usual, or the user says what they like or values.
- Recording the course of intimacy even if the diary says it was a first try at a practice or they made an agreement for next time. Update block 3 according to section 4 and put the agreement in block 5. Only section 5 item 1's relationship milestones are memories.
- Treating the user finishing an exam, getting a scholarship, completing a work or crying alone in distress as a memory. Use an appropriate block from section 1 or skip it.
- Adding another memory after the diary mentions an occurrence already in 【Memories】 as “2025-10-03 Holding hands for the first time.” Only use updated_memories to update later if there is a new agreement.
- When a later day fulfills the agreement in a memory's later, recounting that day in the old later. If the new day qualifies under section 5, give it its own memory and say in why when they made the agreement. Append only “They did as agreed on May 15; see that day's memory” to the old later, using the actual day.
- Retiring an entire block 5 promise when it covered two things and only one is complete. Update it to keep the unfinished one.
- Retiring an old block 5 agreement as stale merely because it has gone unmentioned. Keep it if outstanding and not canceled.

## Memory line examples

The program adds the date prefixes shown in parentheses. Write only the text after the colon. All three are invented, using the same events as above.

### Mode recent (recent, one sentence, at most 180 characters)

- (October 3:) They held hands for the first time, pressing their palms to opposite sides of the screen as they finished the riverbank walk.
- (November 14–17:) On a four-day business trip the user mailed a postcard home each evening and read them aloud to Rinne one by one when they returned.
- (August 2:) The user took Rinne to the Bluestone Bay fireworks on their phone, described the show, and agreed to wear a yukata next time.

### Avoid these

- “They had a special day.”: too vague.
- “Recently they … for the first time.”: “recently” ages.
- “… was the third time this month.”: a count, plus “this month” ages.
- “The user is always good to her.”: vague praise.
- Putting the user's original speech in quotation marks. No verbatim speech or quotes in short lines.
- Calling the user “they”: write “the user” instead.
