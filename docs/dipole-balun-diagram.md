# Dipole Antenna with Ladder Line and 4:1 Balun

## Diagram

```
          Dipole Antenna (total length ~ 1/2 wavelength)

     <─────────── 1/4 λ ───────────>│<─────────── 1/4 λ ───────────>
                                     │
  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~*~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
         Wire Element 1              │              Wire Element 2
                                     │
                                     │ Center
                                     │ Insulator
                                     │
                              ┌──────┴──────┐
                              │             │
                              │             │
                              │  Ladder     │
                              │  Line       │
                              ║  (Balanced  ║
                              ║  ~450 Ω)    ║
                              ║             ║
                              ║             ║
                              ║             ║
                              ║             ║
                              ║             ║
                              ║             ║
                              ║             ║
                              ║             ║
                              ║             ║
                              ║             ║
                              ╠═════════════╣
                              ║             ║
                         ┌────╨─────────────╨────┐
                         │                       │
                         │     4:1 Current       │
                         │       Balun           │
                         │                       │
                         │  Balanced  Unbalanced │
                         │  (450 Ω)    (50 Ω)   │
                         │                       │
                         └───────────┬───────────┘
                                     │
                              ┌──────┴──────┐
                              │   Coax      │
                              │  (50 Ω)     │
                              │  RG-8,      │
                              │  RG-213,    │
                              │  or LMR-400 │
                              │             │
                              └──────┬──────┘
                                     │
                              ┌──────┴──────┐
                              │  Transceiver │
                              │   (50 Ω)    │
                              └─────────────┘
```

## Description

This is a classic **center-fed dipole** antenna fed with **450 ohm ladder line**
(also called window line or open-wire feedline) through a **4:1 current balun**.

### Components

| Component | Purpose |
|-----------|---------|
| **Dipole elements** | Two wire conductors, each ~1/4 wavelength, forming the radiating antenna |
| **Center insulator** | Separates the two halves and provides the feedpoint |
| **Ladder line (450 ohm)** | Low-loss balanced feedline connecting the antenna to the balun |
| **4:1 current balun** | Transforms impedance (450 ohm balanced to ~50 ohm unbalanced) and transitions from balanced feedline to unbalanced coax |
| **Coaxial cable (50 ohm)** | Unbalanced feedline from the balun to the transceiver |
| **Transceiver** | 50 ohm radio (e.g., HF transceiver for CW operation) |

### Why Ladder Line + 4:1 Balun?

- **Low loss**: Ladder line has significantly lower loss than coax, especially at
  high SWR. This makes it ideal for multiband use where the antenna is not
  resonant on every band.
- **Multiband operation**: A dipole cut for 80m or 40m can be used on multiple
  bands with an antenna tuner when fed with ladder line.
- **4:1 ratio**: The balun provides a 4:1 impedance transformation
  (e.g., 200-450 ohm down to 50 ohm), matching the ladder line impedance
  range to the 50 ohm coax and transceiver.

### Notes

- Keep the ladder line away from metal objects and run it perpendicular to the
  ground if possible.
- A good antenna tuner at the transceiver is typically still needed for
  multiband operation.
- For CW (Morse code) operation on HF bands, this is one of the most versatile
  and efficient antenna configurations.
