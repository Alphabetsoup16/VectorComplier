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

**Let people change something and see what stays the same.** Sell one more seat. The profit changes. The program stays the same.

Use this guide for GitHub Pages, README figures, social previews and public research illustrations. [SITE.md](SITE.md) covers publishing and checks. The values above describe the default sizes and both palettes. For implementation, edit [site.css](site.css).

## First impression

A visitor should be able to answer three questions in order.

1. **What does it do?** A language model can choose the steps of a small program without spelling out its source code.
2. **What can I keep?** A WebAssembly file. Change an input, run it again, then download the very same file.
3. **How far does it work?** Show the measured result, the competing approach and one limitation together.

Show one working example. On wide screens put the explanation on the left and the controls on the right. Stack them on phones. Explain which part came from the model and what runs locally.

## Voice

Write like the person who built it, sitting beside someone trying it for the first time. Start with familiar nouns. Use a number if it makes the sentence easier to picture. Show what changes when someone runs the same tool on new data. Explain the distinct benefit of skipping source generation separately. Save implementation names for the second explanation.

| Moment | Copy |
| --- | --- |
| Shared headline | AI that builds programs without writing source code. |
| Supporting line | The model chooses operations. VectorCompiler turns them directly into runnable WebAssembly with zero source-code tokens. |
| Invitation | Slide to sell tickets |
| Explanation | Sell 60 seats and the show breaks even. |
| Research limit | Longer programs and unfamiliar tasks are still open research questions. |

Use **VectorCompiler** for the project and **execution model** for the idea. Say **zero source-code tokens**. Reading the request, selecting instructions and running the program still take work. Distinguish a prepared example, a recorded run and live inference at the point of use. Reserve “proved” for a named property with a proof. Keep a useful number next to its scope and link to public evidence. Skip superlatives, launch countdowns and “enterprise-ready” language.

## Visual identity

- Keep the [three-layer V](assets/logo.svg) intact. Use it at 32–40 px beside the wordmark with clear space equal to a quarter of the mark’s width around the lockup. Use the name once. The mark is the one place where the existing luminous gradient belongs.
- A warm paper background and an almost white working surface carry the light theme. Dark mode uses charcoal with a hint of green. Start with light on the first visit and keep the theme control visible. Match structure and meaning across themes.
- Map **blue to an input or action**, **violet to an intermediate operation**, **green to a result**. Show the label, symbol or value as well. For the ticket diagram, show “8 × $6” in blue, “$48 + $2” in violet and “Total $50” in green. Keep decorative rules neutral. Reserve red for a problem with a concrete recovery.
- Use one strong contrast per view. A large dark headline and a green total are enough. Avoid gradients behind text, glowing dots, artificial terminal windows, stock photography and rows of feature badges. Leave empty space around the one thing worth looking at.
- In research figures, draw the actual operation or data dependency. Use the same direction for the path through every figure. A simple line can connect two calculations. Distinguish an explanatory diagram from a measured trace.

### Give the result a familiar shape

Fill one seat per ticket sold. Show profit or loss in words and dollars on the ticket. Keep all numerical information readable without color or the seating diagram.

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

Stack the hero below 980 px. Keep controls usable at 320 px and avoid horizontal scrolling.

## The working example

Change the sales count, read the result, then compare the two model outputs. Keep one primary download and a quieter Python link.

- Recompute immediately. Keep focus in the control. Announce the result politely. Never animate a count through incorrect values.
- When input is invalid, clear the old answer and identify the field, unit and allowed range in text. Give a usable local route if WebAssembly cannot start.
- Keep motion under 200 ms for state changes. Respect reduced motion. Use a visible 3 px focus ring with space around it. Check keyboard operation, 200% zoom and both themes. Aim for 4.5:1 contrast on normal text and 3:1 on control boundaries.
- Distinguish tests on individual inputs from a proof of a specific property.

## Carry it across surfaces

**Pages.** Show the working program first, explain the two ways to make it, then give measured results. Keep old bookmarks useful without keeping old demos on the page.

**README.** Use the same PNG as the social card. Put the paired counts and units in accessible text, with a link to the measurements. Keep price examples hypothetical and distinguish new generations from repeated runs.

**Social preview.** Render `assets/social-preview.svg` at 1280 × 640 after fonts load. Leave 80 px around the content. Lead with the path from prompt to program. Keep model names, timings, prices and speedups in labeled benchmark sections so the card stays current. Update the PNG and the Pages image revision together.

**Evidence.** Keep a zero baseline for bars. Label values, units and the direction of improvement. Show the model, suite, denominator, attempt budget, supplied inputs and timing boundary in the caption. Say when another approach did better. Never promote a private trial to a public claim.

## Design review

A new visitor should understand what the model produced, what the compiler did, and why changing the sales count needs no new inference.

## Before shipping

Check the mark, headline, terminology and color roles across surfaces. Follow the [site checklist](SITE.md).
