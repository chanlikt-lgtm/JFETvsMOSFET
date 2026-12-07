"""Read approximate 4 us current and temperature from the Wu et al. Fig. 7 raster."""
import argparse
from pathlib import Path

import fitz
import numpy as np

from audit_checks import write_csv


def figure7_image(path):
    with fitz.open(path) as document:
        page = next(p for p in document if 'Fig. 7 FE simulation' in ' '.join(p.get_text().split()))
        entry = next(i for i in page.get_images() if i[2:4] == (872, 472))
        pix = fitz.Pixmap(document, entry[0])
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]


def trace(image, columns, ymin, ymax):
    result = []
    for x in columns:
        pixels = image[ymin:ymax, x]
        dark = (np.ptp(pixels, axis=1) < 20) & (pixels.mean(axis=1) < 220)
        y = ymin + np.flatnonzero(dark)
        if len(y):
            result.append((x, float(np.median(y))))
    return np.array(result)


def readout(image):
    # Centres of the printed left/right axes and axis ticks in the embedded raster.
    x0, x5, y0, y160, y1200 = 161.5, 699.5, 353.5, 24.5, 71.5
    for device, current_rows, temp_rows, peak_cols, peak_rows in [
        ('mos', (238, 250), (101, 117), range(242, 270), (97, 112)),
        ('jfet', (270, 282), (186, 199), range(224, 246), (137, 153)),
    ]:
        # Centred on x=592 at 4 us. The extra columns fill gaps in the dashed line.
        final_cols = range(589, 596)
        i_end = np.median(trace(image, final_cols, *current_rows)[:, 1])
        t_end = np.median(trace(image, final_cols, *temp_rows)[:, 1])
        xt = trace(image, peak_cols, *peak_rows)
        ypk = np.min(xt[:, 1])
        xpk = np.median(xt[xt[:, 1] <= ypk + .5, 0])
        i_end_A = (y0 - i_end) * 160 / (y0 - y160)
        i_peak_A = (y0 - ypk) * 160 / (y0 - y160)
        yield dict(device=device, frame_us=4., col_at_4us=x0 + 4*(x5-x0)/5,
                   current_row_px=float(i_end), temperature_row_px=float(t_end),
                   approximate_ID_A=float(i_end_A), approximate_peak_ID_A=float(i_peak_A),
                   approximate_peak_time_us=float((xpk-x0)*5/(x5-x0)),
                   end_over_peak=float(i_end_A/i_peak_A),
                   approximate_peak_lattice_C=float((y0-t_end)*1200/(y0-y1200)),
                   readout_scale_A_per_px=160/(y0-y160), readout_scale_C_per_px=1200/(y0-y1200))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference_pdf', type=Path)
    parser.add_argument('output_csv', type=Path)
    args = parser.parse_args()
    write_csv(args.output_csv, list(readout(figure7_image(args.reference_pdf))))
