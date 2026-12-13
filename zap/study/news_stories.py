"""Fictional local-news briefs. Each topic has four independently selectable developments."""

# Headline, opening, detail sentence and question, hidden meaning question, (evidence, answer) choices.
STORIES = [
    (
        "Library revisits the weekend book run",
        "The library board reviewed its trial book delivery service.",
        "The team counted {} requests in its first week.",
        "How many requests did the library count in its first week?",
        "What change would best address the difficulty in the library story?",
        (
            (
                "Many books came back with damp covers after the bicycles went through rain.",
                "Pack the books in waterproof bags",
            ),
            (
                "Drivers kept arriving at the listed houses after their readers had left for work.",
                "Offer a choice of drop-off times",
            ),
            (
                "Two villages with the same street names repeatedly received each other's books.",
                "Include the village on each address label",
            ),
            (
                "The heaviest boxes would not fit in the baskets on the delivery bicycles.",
                "Divide large loads into smaller parcels",
            ),
        ),
    ),
    (
        "Visitors try the museum audio tour",
        "Museum staff spent Saturday watching visitors try a new tour.",
        "A volunteer counted {} visitors in the trial.",
        "How many visitors joined the museum trial?",
        "Which improvement would help the museum visitors described here?",
        (
            (
                "People understood the talks but could hardly hear them beside a busy exhibition fan.",
                "Provide headphones",
            ),
            (
                "Listeners got useful descriptions, often while standing in front of the wrong painting.",
                "Match each recording to a numbered exhibit",
            ),
            (
                "Several groups arrived with children who could hear every word but did not know the specialist terms.",
                "Record a plain-language version",
            ),
            (
                "Devices worked in the morning but ran flat before the last afternoon group arrived.",
                "Add a midday charging break",
            ),
        ),
    ),
    (
        "Ferry crew looks at the morning crossing",
        "The harbor committee heard from commuters on the first sailing.",
        "The survey included {} passengers.",
        "How many passengers took the ferry survey?",
        "Which change fits what happened at the ferry?",
        (
            (
                "People were still buying paper tickets when the nearly empty boat pulled away.",
                "Sell tickets before boarding begins",
            ),
            (
                "Everyone had a ticket and reached the boat on time, but many had to stay behind on the full quay-side sailing.",
                "Schedule a second sailing",
            ),
            (
                "Visitors with tickets kept going to the fishing pier at the other end of the quay.",
                "Mark the route to the passenger pier",
            ),
            (
                "The connecting bus regularly reached the slip a few minutes after the boat departed.",
                "Coordinate the bus and boat timetables",
            ),
        ),
    ),
    (
        "Bakery reviews its bread stall",
        "The neighborhood bakery compared notes from its market stall.",
        "The owner set aside {} loaves for the trial.",
        "How many loaves did the bakery set aside?",
        "What should the stall change first?",
        (
            (
                "Wrapped loaves arrived warm and the steam left the crust soft inside each bag.",
                "Cool the loaves before wrapping",
            ),
            (
                "Customers kept asking which loaves contained seeds because every basket carried the same sign.",
                "Label the baskets separately",
            ),
            (
                "The final customers saw bare shelves even though demand stayed brisk until closing.",
                "Bring a larger batch",
            ),
            (
                "Customers liked the bread but often had only large bills and the cash tin lacked small coins.",
                "Start with more change",
            ),
        ),
    ),
    (
        "Orchestra tries the new rehearsal room",
        "The orchestra spent an evening testing a converted hall.",
        "There were {} musicians at the rehearsal.",
        "How many musicians attended the orchestra rehearsal?",
        "Which adjustment best fits the orchestra's rehearsal?",
        (
            (
                "Each sharp clap bounced back from the bare walls long after the players stopped.",
                "Add sound-absorbing panels",
            ),
            (
                "The players near the back could hear the beat but a wide column hid the conductor's hands.",
                "Rearrange the seating for a clear sightline",
            ),
            (
                "The printed parts at the rear stands vanished into shadow during the quiet evening session.",
                "Provide lights for the music stands",
            ),
            (
                "Every chair was taken and the late-arriving players had to balance their instruments while standing.",
                "Set out additional chairs",
            ),
        ),
    ),
    (
        "Gardeners check the school plots",
        "Pupils compared the plants on several rows behind the school.",
        "They marked {} plants for the survey.",
        "How many plants did the school mark?",
        "Which first step fits the school garden report?",
        (
            (
                "Water stood on the low rows two days after the rain and the outlets were blocked with leaves.",
                "Clear the drainage channels",
            ),
            (
                "The soil remained dusty below the surface where a split hose emptied onto the path.",
                "Repair the watering hose",
            ),
            (
                "Tender leaves had fresh bites each morning and the pupils found snails under the pots.",
                "Protect the beds from snails",
            ),
            (
                "Seedlings on the sheltered side leaned far toward a narrow strip of afternoon sunlight.",
                "Move the trays into better light",
            ),
        ),
    ),
    (
        "Teams test the pool scoreboard",
        "Swimmers and timekeepers tried the scoreboard during a practice meet.",
        "The club entered {} swimmers in the trial.",
        "How many swimmers entered the scoreboard trial?",
        "What would fix the trouble reported at the pool?",
        (
            (
                "The clock matched the officials' watches, but spectators on the far side squinted at its tiny digits.",
                "Use larger numerals",
            ),
            (
                "Lane times were accurate, but each one appeared next to the swimmer in the neighboring lane.",
                "Correct the lane assignments",
            ),
            (
                "The board worked indoors but the afternoon sun reflected straight off the glass toward the stands.",
                "Shield the display from glare",
            ),
            (
                "The timing system kept recording laps while the board showed the same old result until someone reloaded it.",
                "Refresh the display feed automatically",
            ),
        ),
    ),
    (
        "Theater company tests its matinee",
        "The theater company invited neighbors to a preview performance.",
        "The invitation went to {} households.",
        "How many households got the theater invitation?",
        "Which change would help at the next matinee?",
        (
            (
                "Several visitors found their seats occupied by people with identical row and seat numbers on valid tickets.",
                "Remove duplicate seat bookings",
            ),
            (
                "The printed start time was correct, but guests arriving by bus could not reach the hall until the opening scene was over.",
                "Move the start to fit the bus service",
            ),
            (
                "The actors spoke clearly on stage while the audience behind the balcony rail could barely hear a line.",
                "Improve sound coverage in the rear seats",
            ),
            (
                "Guests reached the main lobby in time but wandered past an unmarked corridor leading to the studio stage.",
                "Signpost the studio entrance",
            ),
        ),
    ),
    (
        "Residents put the street map to work",
        "The council handed a trial edition of its walking map to residents.",
        "Staff printed {} copies for the trial.",
        "How many street maps did staff print?",
        "Which edit would most help users of the street map?",
        (
            (
                "Readers could trace the route but mistook the blue dots for fountains when they meant benches.",
                "Explain the symbols in a legend",
            ),
            (
                "Walkers reached a fence where the map still showed a footbridge removed last year.",
                "Update the crossing information",
            ),
            (
                "Visitors understood the landmarks but kept guessing how long the walk between them would be.",
                "Add a distance scale",
            ),
            (
                "Readers turning the sheet at the station could not tell which edge faced north.",
                "Add a compass arrow",
            ),
        ),
    ),
    (
        "Cinema previews a restored feature",
        "The cinema invited a test audience to watch its restored feature.",
        "The manager reserved {} seats for the preview.",
        "How many seats were reserved for the cinema preview?",
        "Which adjustment fits the cinema preview?",
        (
            (
                "The opening dialogue matched the lips, but voices drifted farther behind as the film continued.",
                "Correct the audio playback rate",
            ),
            (
                "Every line of dialogue arrived exactly half a second after the lips moved, from the first scene to the last.",
                "Shift the audio start time",
            ),
            (
                "The moving picture looked sharp, but both ends of the subtitles fell outside the projected frame.",
                "Fit the subtitles within the picture",
            ),
            (
                "All edges looked soft, including the projector's own menu, although the digital file was sharp.",
                "Adjust the projector focus",
            ),
        ),
    ),
    (
        "Volunteers sort the clothing collection",
        "A neighborhood group reviewed its first collection of winter clothing.",
        "Volunteers counted {} parcels at the depot.",
        "How many parcels did the clothing depot count?",
        "Which change addresses the trouble at the clothing depot?",
        (
            (
                "Families received suitable coats in boxes that routinely contained the wrong sizes.",
                "Sort and mark boxes by size",
            ),
            (
                "Coats were dry when donated but rain reached the uncovered crates while they waited outside.",
                "Cover the waiting crates",
            ),
            (
                "Good coats were still at the depot after the last available collection van had left full.",
                "Arrange another van trip",
            ),
            (
                "Families kept going to the former depot because the flyers still carried last year's address.",
                "Correct the address on the flyers",
            ),
        ),
    ),
    (
        "Runners try the park course",
        "The running club staged a practice lap before its open meet.",
        "The marshal checked in {} runners.",
        "How many runners did the marshal check in?",
        "What should change on the park course?",
        (
            (
                "Runners followed the loop easily until an unmarked fork sent several onto a bicycle trail.",
                "Mark the junction",
            ),
            (
                "Runners stayed on course, but most found the water tables already empty by the second lap.",
                "Restock drinks during the run",
            ),
            (
                "The starter's flag was visible at the front, while runners packed behind the bend learned about the start from others moving.",
                "Add a start signal the whole field can hear",
            ),
            (
                "Everyone followed the marked loop, but repeated wheel measurements placed the finish well short of the advertised distance.",
                "Remeasure and extend the course",
            ),
        ),
    ),
    (
        "Archive opens its photo collection",
        "Local historians invited readers to try a searchable collection of photographs.",
        "The first release contained {} photographs.",
        "How many photographs were in the archive's first release?",
        "What improvement fits the photo archive?",
        (
            (
                "Searching by the old street names found the pictures, while today's names for those same streets returned nothing.",
                "Index both historical and current place names",
            ),
            (
                "The right pictures came up, but their captions gave the year one decade too early throughout one album.",
                "Correct the dates on the album",
            ),
            (
                "The previews were legible, but enlarging them revealed squares that hid faces and small lettering.",
                "Rescan the originals at higher resolution",
            ),
            (
                "Researchers kept saving several results that turned out to be copies of the very same print.",
                "Group duplicate photographs",
            ),
        ),
    ),
    (
        "Cafe measures its refill service",
        "The cafe ran a trial of reusable cups at the community hall.",
        "The trial started with {} cups.",
        "How many cups did the cafe start with?",
        "What should the cafe change after the trial?",
        (
            (
                "Guests returned the cups as asked, but clean ones ran out while the washer sat full of dirty cups awaiting its only evening cycle.",
                "Wash cups more often",
            ),
            (
                "Clean cups were plentiful, but people carried used ones home because there was no marked place to leave them.",
                "Set up a signed return point",
            ),
            (
                "The cups stayed upright, yet coffee leaked from the join where the supplied lids were slightly too wide.",
                "Fit lids of the correct size",
            ),
            (
                "Guests understood the deposit, but the cashier had no way to refund people who paid by card.",
                "Enable card deposit refunds",
            ),
        ),
    ),
    (
        "Market growers trial a weighing station",
        "Growers brought standard weights to check the market's shared scale.",
        "The market logged {} test weighings.",
        "How many test weighings did the market log?",
        "Which correction fits the weighing station?",
        (
            (
                "The empty tray read three units, and every standard read exactly three units heavy.",
                "Reset the zero point",
            ),
            (
                "The empty tray read zero, but doubling a reference load also doubled the size of its error.",
                "Calibrate the scale factor",
            ),
            (
                "A single standard gave different readings until a volunteer held the rocking table steady.",
                "Stabilize the table",
            ),
            (
                "The display agreed with the standards in kilograms, but printed tickets used the same numbers and called them pounds.",
                "Correct the unit label on tickets",
            ),
        ),
    ),
    (
        "Book club checks its meeting notices",
        "The book club asked members about a trial round of notices.",
        "The secretary sent {} notices.",
        "How many notices did the book-club secretary send?",
        "What would help with the book club's meeting notices?",
        (
            (
                "Members read the correct date but went to the old branch named at the top of every message.",
                "Update the venue",
            ),
            (
                "Notices carried the correct details but were sent the morning after the meeting had already ended.",
                "Send the notices earlier",
            ),
            (
                "Many members received two identical notices because the same people appeared on both mailing lists.",
                "Deduplicate the mailing list",
            ),
            (
                "Members got the email on time but the meeting time was in an image that their screen readers skipped.",
                "Include the time as readable text",
            ),
        ),
    ),
    (
        "Print shop studies the fair posters",
        "The fair committee compared a design proof with the posters delivered by the local shop.",
        "The shop supplied {} posters.",
        "How many posters did the print shop supply?",
        "Which change fits the fair posters?",
        (
            (
                "The digital proof already lacked its bottom line and the printed sheets exactly matched it.",
                "Expand the digital page bounds",
            ),
            (
                "Uncut sheets carried the whole design, but finished copies lost a strip along the right edge.",
                "Adjust the trimming guide",
            ),
            (
                "The proof used deep red, but every delivered sheet was pale where the red ink cartridge had run low.",
                "Replenish the red ink",
            ),
            (
                "The graphics matched the proof perfectly, but a worn-out event date was still written in the design.",
                "Revise the poster text",
            ),
        ),
    ),
    (
        "Potters unpack the exhibition pieces",
        "Potters opened the trial shipment before the spring exhibition.",
        "The packing list showed {} bowls.",
        "How many bowls were on the packing list?",
        "What would improve the potters' next shipment?",
        (
            (
                "Bowls knocked against each other where the dividers left wide gaps; pieces from snug compartments survived.",
                "Cushion the gaps between bowls",
            ),
            (
                "The bowls arrived intact, but makers could not tell whose work was whose after paper tags fell away.",
                "Attach durable maker labels",
            ),
            (
                "The ceramics were whole, but the depot held the boxes for days because the destination postcode was missing.",
                "Complete the shipping addresses",
            ),
            (
                "The boxes reached the right gallery undamaged while the unpacking crew waited at another entrance.",
                "Agree on a receiving entrance",
            ),
        ),
    ),
    (
        "Choir checks the song sheets",
        "The community choir tried freshly printed song sheets at rehearsal.",
        "The librarian handed out {} song sheets.",
        "How many song sheets did the choir librarian hand out?",
        "Which change fits the choir's rehearsal?",
        (
            (
                "The notes were right, but singers lost their place because the pages came stapled in the wrong sequence.",
                "Put the pages in order",
            ),
            (
                "Every page was in order, but the altos had each received a tenor part.",
                "Distribute the correct voice parts",
            ),
            (
                "Singers had the right parts, but several could not read the tiny lyrics from a music stand.",
                "Increase the lyric type size",
            ),
            (
                "Everyone could read the words, but the new final verse agreed with an older arrangement than the conductor's score.",
                "Use the conductor's current edition",
            ),
        ),
    ),
    (
        "Repair club opens its booking desk",
        "Neighbors tried the repair club's new appointment system.",
        "The club recorded {} appointments.",
        "How many appointments did the repair club record?",
        "Which change fits the repair club's booking desk?",
        (
            (
                "Everyone arrived on time, but several valid confirmations listed the same volunteer in the same slot.",
                "Prevent overlapping bookings",
            ),
            (
                "Tools and volunteers were ready, yet many people missed appointments they had booked weeks earlier and forgotten.",
                "Send reminders shortly before appointments",
            ),
            (
                "Customers knew their times but arrived with bicycles for a volunteer who repaired radios.",
                "Match each appointment to the right skill",
            ),
            (
                "The desk confirmed every request, including appointments after the building's door had been locked for the night.",
                "Limit bookings to opening hours",
            ),
        ),
    ),
]
