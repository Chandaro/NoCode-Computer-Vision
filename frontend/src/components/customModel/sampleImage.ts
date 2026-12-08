/**
 * Shared mutable reference: the project-dataset sample image shown as the
 * INPUT layer of the activation visualisations. Stays null until one loads;
 * the input case then falls back to the synthetic "house" image so there is
 * always something to show.
 */
let sampleInputImage: HTMLImageElement | null = null

export function getSampleInputImage(): HTMLImageElement | null {
  return sampleInputImage
}

export function setSampleInputImage(img: HTMLImageElement | null): void {
  sampleInputImage = img
}
