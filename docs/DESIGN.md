---
version: alpha
name: VectorCompiler
description: A warm, plainspoken visual language for execution models, from an editable example to the evidence behind it.
colors:
  canvas: "#F8F6F0"
  surface: "#FFFEFA"
  ink: "#202522"
  secondary: "#575F59"
  divider: "#DCDDD5"
  control: "#818881"
  primary: "#175AA3"
  on-primary: "#FFFFFF"
  intermediate: "#71529E"
  result: "#11684F"
  receipt: "#E3F2E9"
  illustration: "#C86A36"
  error: "#A33324"
  night-canvas: "#171B1A"
  night-surface: "#212624"
  night-ink: "#F6F4EC"
  night-secondary: "#BBC3BC"
  night-divider: "#3C443F"
  night-control: "#87958C"
  night-primary: "#8BC6FF"
  night-on-primary: "#141D25"
  night-intermediate: "#CAB4F5"
  night-result: "#79DEB9"
  night-receipt: "#14382F"
  night-illustration: "#FFB77F"
  night-error: "#FFAB99"
typography:
  display:
    fontFamily: "system-ui, sans-serif"
    fontSize: 60px
    fontWeight: 650
    lineHeight: 1.06
    letterSpacing: -0.033em
  emphasis:
    fontFamily: "Georgia, serif"
    fontSize: 62px
    fontWeight: 400
    lineHeight: 1.12
  body:
    fontFamily: "system-ui, sans-serif"
    fontSize: 17px
    lineHeight: 1.55
  data:
    fontFamily: "ui-monospace, monospace"
    fontSize: 14px
    lineHeight: 1.5
rounded:
  field: 8px
  button: 12px
  panel: 22px
spacing:
  unit: 4px
  gap: 16px
  inset: 32px
  section: 80px
---

# VectorCompiler

**Let people change something and see what stays the same.** Start with the same 96 readings on Pages and in the README. Mark the six changes above 25. Show how changing a reading affects the result and how choosing a different operation changes the program.

Use this guide for GitHub Pages, README figures, social previews and public research illustrations. [SITE.md](SITE.md) covers publishing and checks. The values above describe the default sizes and both palettes. For implementation, edit [site.css](site.css).

## First impression

A visitor should be able to answer three questions in order.

1. **What does it do?** A language model can choose the steps of a small program without spelling out its source code.
2. **What can I keep?** A WebAssembly file. Change an input, run it again, then download the very same file.
3. **How far does it work?** Show the measured result, the competing approach and one limitation together.

Give the first screen one working example. On wide screens put the explanation on the left and the playground on the right. On a phone, put “Try the demo” before the long explanation and let it jump to the controls. Keep a visible “Prepared examples” note above the fields. The browser runs the file. No model runs in the playground.

## Voice

Write like the person who built it, sitting beside someone trying it for the first time. Start with familiar nouns. Use a number if it makes the sentence easier to picture. Show what changes when someone runs the same tool on new data. Explain the distinct benefit of skipping source generation separately. Save implementation names for the second explanation.

| Moment | Copy |
| --- | --- |
| Shared headline | AI that builds programs without writing source code. |
| Supporting line | The model chooses operations. VectorCompiler turns them directly into runnable WebAssembly with zero source-code tokens. |
| Invitation | Try the monitor |
| Explanation | One spike triggers two alerts as the load rises and falls. |
| Recovery | Enter a whole number from 0 to 10,000. |
| Research limit | Longer programs and unfamiliar tasks are still open research questions. |

Use **VectorCompiler** for the project and **execution model** for the idea. Say **zero source-code tokens**. Reading the request, selecting instructions and running the program still take work. Distinguish a prepared example, a recorded run and live inference at the point of use. Reserve “proved” for a named property with a proof. Keep a useful number next to its scope and link to public evidence. Skip superlatives, launch countdowns and “enterprise-ready” language.

## Visual identity

- Keep the [three-layer V](assets/logo.svg) intact. Use it at 32–40 px beside the wordmark with clear space equal to a quarter of the mark’s width around the lockup. Use the name once. The mark is the one place where the existing luminous gradient belongs.
- A warm paper background and an almost white working surface carry the light theme. Dark mode uses charcoal with a hint of green. Start with light on the first visit and keep the theme control visible. Match structure and meaning across themes.
- Map **blue to an input or action**, **violet to an intermediate operation**, **green to a result**. Show the label, symbol or value as well. For the ticket diagram, show “8 × $6” in blue, “$48 + $2” in violet and “Total $50” in green. Keep decorative rules neutral. Reserve red for a problem with a concrete recovery.
- Use one strong contrast per view. A large dark headline and a green total are enough. Avoid gradients behind text, glowing dots, artificial terminal windows, stock photography and rows of feature badges. Leave empty space around the one thing worth looking at.
- In research figures, draw the actual operation or data dependency. Use the same direction for the path through every figure. A simple line can connect two calculations. Distinguish an explanatory diagram from a measured trace.

### Give the result a familiar shape

For the ticket example, the answer is printed on a mint ticket with two small notches. A striped sun above fine green curves gives it the feel of an admission stub. Within the playground, reserve this illustration for tickets. Use the signal for the README banner and keep the sun on the social card. Other examples use a plain result area. The artwork carries no information and stays hidden from assistive technology.

- Put the number first and the calculation directly beneath it. Leave the right side for the illustration. Hide the artwork when a long total needs the space.
- Keep the preset beside the question. Let it wrap below the question on phones. Keep the file name, size and download in place as the inputs change.
- After “Try 12 tickets”, show $74 and explain why the extra four tickets add $24. Provide a reset. Keep this explanation specific to that preset.

## Type and space

Use system fonts with no external requests. Mirror the three CSS font stacks in standalone SVGs. GitHub controls the surrounding Markdown type. Export the social SVG at its native size after fonts load. Set headings in sentence case. Let a short italic Georgia phrase finish the main headline. Keep buttons, measurements and section headings upright. Use tabular numbers so the total stays put as it changes. Use monospace for operations, code and compact figure labels.

| Element | Target |
| --- | --- |
| Main headline | 38–60 px, 1.06 line height, 650 weight, balanced lines |
| Section title | 32–48 px, 1.1 line height |
| Body and lead | 16–17 px body, 18–20 px lead, 1.55 line height, up to 64 characters per line |
| Results | 32–44 px, 650 weight, units always visible |
| Supporting text | 14–15 px, sentence case |
| Page | Up to 1180 px wide, about 5% gutters, 64–96 px between chapters |
| Playground | 20–32 px inset, 16 px on phones, one fine border and a soft shadow |
| Controls | 44 px minimum target height, 8–12 px corners, 12 px between fields |

Stack the hero below 1040 px. On a phone, keep the three benchmark controls in one row. At 320 px, give labels room to wrap and move actions to the next line. Never shrink the entire page to fit a diagram.

## The working example

Choose an example, edit a value, read the result and calculation, then inspect or download the file. Make “Try the demo” focus the first field so a keyboard user can start typing immediately. Use one filled blue action per section. Keep secondary links quiet and recognizable. Put disassembly and bytes behind “Inspect the file”.

- Recompute immediately. Keep focus in the control. Announce the result politely. Never animate a count through incorrect values.
- When input is invalid, clear the old answer and identify the field, unit and allowed range in text. Give a usable local route if WebAssembly cannot start.
- Keep motion under 200 ms for state changes. Respect reduced motion. Use a visible 3 px focus ring with space around it. Check keyboard operation, 200% zoom and both themes. Aim for 4.5:1 contrast on normal text and 3:1 on control boundaries.
- Explain the comparison exercise as a search for a case where two rules disagree. A finite search cannot establish general equivalence.

## Carry it across surfaces

**Pages.** Lead with measured program creation time, then one editable example. Put technical details and other examples behind disclosures. Preserve example URLs, including [the ticket example](https://alphabetsoup16.github.io/VectorComplier/#tickets). Use the existing static HTML, CSS and JavaScript.

**README.** Lead with the shared headline, a one-sentence explanation and a link to try it. Show one program with two inputs in a static figure. Give the result in nearby text. Use a self-contained background for SVGs so GitHub themes cannot erase labels.

**Social preview.** At 1280 × 640, leave 80 px at the edges. Put the mark and name together. Set the shared headline large enough to read at 320 px wide. Keep the striped sun clear of the headline and let the curves bleed off the bottom edge. Drop secondary material before reducing headline size.

**Evidence.** Keep a zero baseline for bars. Label values, units and the direction of improvement. Show the model, suite, denominator, attempt budget, supplied inputs and timing boundary in the caption. Say when another approach did better. Never promote a private trial to a public claim.

## Design review

| Check | What a visitor should experience |
| --- | --- |
| First five seconds | “The model makes a program I can keep.” |
| First change | The answer changes. The downloadable file stays identical. |
| First mistake | An invalid amount clears the total. A message explains how to fix it. |
| First skeptical question | A counterexample shows how two plausible rules can disagree. |
| First performance claim | A reader can tell structural checks from task success and open the public measurements. |

## Before shipping

Ask a new reader to change the pay rate and explain what ran. They should be able to tell that the file stayed the same and that the page did not call an AI. Check the mark, headline, terminology and color roles across surfaces. Follow the [site checklist](SITE.md), including `./scripts/dev.py check --site`, before publishing.
