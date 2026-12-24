// Public examples only. Review text paraphrased for the case study.
const exportsTried=[
  [
    "Spotify",
    "too many ads",
    "148",
    "REV-106",
    "A listener reports hearing three ads in a row.",
    [
      [
        "What to verify first",
        "Do logs show separate breaks queued back to back, or several ads inside one break? Only test the change if separate breaks are adjacent."
      ],
      [
        "Proposed change",
        "After an ad break ends, defer any second queued break until a track has played. Leave ads inside one break unchanged."
      ],
      [
        "Acceptance criterion",
        "Queue two breaks together. Playback must start a music track between them, including after a reconnect."
      ],
      [
        "Success measure",
        "Compare consecutive breaks per listening hour with the existing scheduler. Monitor ad revenue per listening hour."
      ]
    ]
  ],
  [
    "Kindle",
    "sync",
    "147",
    "REV-138",
    "A reader says their Android phone and iPad won\u2019t sync.",
    [
      [
        "What to verify first",
        "Can a reader on the same account sync the same book between an online Android phone and an iPad? Check whether the last page or the whole book is missing."
      ],
      [
        "Proposed change",
        "Show the last successful sync time and a retry action when a progress update fails. Never overwrite a newer reading position silently."
      ],
      [
        "Acceptance criterion",
        "Interrupt sync on one device, reconnect and retry. A second device should offer the newer page. A failed retry must keep the old page intact."
      ],
      [
        "Success measure",
        "Track successful cross-device position updates within one minute of retry and count unexpected backward jumps."
      ]
    ]
  ],
  [
    "Strava",
    "GPS",
    "141",
    "REV-013",
    "A runner loses GPS tracking and sees their average pace change.",
    [
      [
        "What to verify first",
        "Compare signal loss and pace changes on a recorded test run against a reference route."
      ],
      [
        "Proposed change",
        "Flag gaps in location data during a run. Mark the affected section in the activity summary and label pace as estimated."
      ],
      [
        "Acceptance criterion",
        "Simulate a location outage mid-run. The summary must mark that interval. A continuous recording must show no warning."
      ],
      [
        "Success measure",
        "Compare unflagged gaps per recorded hour with the current build. Check false warnings on continuous runs."
      ]
    ]
  ],
  [
    "Google Maps",
    "wrong directions",
    "141",
    "REV-067",
    "A driver says the suggested directions have been far off.",
    [
      [
        "What to verify first",
        "Ask for the incorrect turn and compare the route with current road restrictions. Separate navigation errors from voice guidance issues."
      ],
      [
        "Proposed change",
        "After navigation ends, let a driver flag the incorrect turn on the route preview. Require confirmation before sharing a road segment."
      ],
      [
        "Acceptance criterion",
        "After a completed trip, choose one turn and submit. Only the confirmed segment is attached. Cancelling sends nothing."
      ],
      [
        "Success measure",
        "Measure reports with a reproducible incorrect turn per 100 route reports and monitor accidental submissions."
      ]
    ]
  ],
  [
    "Duolingo",
    "running out of energy",
    "138",
    "REV-014",
    "A learner says energy runs out quickly and interrupts practice.",
    [
      [
        "What to verify first",
        "Does a learner run out mid-lesson? Compare starts and exits at low energy with sessions starting full."
      ],
      [
        "Proposed change",
        "Show available energy and a warning before starting a lesson when energy may run out. Keep the option to start."
      ],
      [
        "Acceptance criterion",
        "With low energy, show the warning before the first exercise. Backing out must consume no energy. At full energy omit the warning."
      ],
      [
        "Success measure",
        "Track completions per low-energy visit and monitor lesson starts for a decline."
      ]
    ]
  ],
  [
    "Canva",
    "cancel subscription",
    "117",
    "REV-027",
    "A subscriber finds it hard to cancel.",
    [
      [
        "What to verify first",
        "Check whether the subscription is billed through the app store or directly. Observe where people leave the cancellation path."
      ],
      [
        "Proposed change",
        "Add a Manage subscription action in account settings that routes to the correct billing provider and shows the renewal date."
      ],
      [
        "Acceptance criterion",
        "For a store subscription open the correct store management screen. Returning without confirmation must leave the plan active."
      ],
      [
        "Success measure",
        "Measure time to reach cancellation confirmation for people who start cancellation. Track accidental cancellations separately."
      ]
    ]
  ]
];
