"""Figure 2: test-gene prediction accuracy in held-out individuals."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import BLUE, PURPLE, GREEN, ORANGE, GOLD, initialize, dump, save


def main():
    source, output = initialize("fig2", 13)
    plt.rcParams.update({'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
                         'axes.labelsize': 12, 'axes.titlesize': 13})
    overview = pd.read_csv(source / 'overview.csv', float_precision='round_trip')
    names = overview.display_name.tolist()
    methods = overview.method.tolist()
    values = overview.median_gene_Pearson.to_numpy()
    palette = {'P-SAGE': BLUE, 'R-SAGE': GREEN, 'Enformer-FT': ORANGE,
               'Enformer': GOLD, 'Variformer': '#76a59d',
               'xDecoder': '#607d9d', 'GenePERC': PURPLE}
    figure, axis = plt.subplots(figsize=(6.6, 3.60), layout='constrained')
    figure.set_constrained_layout_pads(w_pad=.055, h_pad=.065)
    bars = axis.barh(range(len(methods)), values, color=[palette[m] for m in methods],
                     height=.62, edgecolor='none')
    axis.set_yticks(range(len(methods)), names, fontsize=12)
    axis.invert_yaxis()
    axis.tick_params(axis='y', length=0, pad=7)
    axis.set_xlim(-.05, .15)
    axis.set_xticks([-.04, 0, .04, .08, .12])
    axis.set_xlabel('Median gene-wise Pearson $r$', fontsize=12)
    axis.set_title('Test genes / Test individuals', fontsize=12.5, pad=8)
    axis.spines['left'].set_visible(False)
    axis.axvline(0, color='#aaaaaa', lw=.65)
    axis.grid(axis='x', color='#eeeeee', lw=.6)
    axis.set_axisbelow(True)
    for index, value in enumerate(values):
        axis.text(max(0, value) + .002, index, f'{value:.4f}', va='center', fontsize=11.5)
    np.testing.assert_array_equal([bar.get_width() for bar in bars], values)
    assert len(figure.axes) == 1
    save(figure, output, 'fig2_prediction_generalization')
    dump(output / 'fig2_values.json', {
        'displayed_panels': ['overview'],
        'overview': {'cell': 'test_test', 'methods': methods, 'values': values.tolist()},
        'test_genes': 118, 'test_individuals': 47,
    })


if __name__ == '__main__':
    main()
