# input examples and nothing else:
# get the number of images from the examples
# template search: example of "diagonal disposition" (up,sx-middle-bot,dx)

# valutazione della ricerca di template per livelli di alpha: 1.25, 1.5, 1.75, 2
# valutazione della ricerca di template per numerosità del set di calibrazione: 2, 3, 4, 5, 10
# valutazione della ricerca di template con set di esempi randomizzati: K = 5
# valutare il numero di pagine trovate rispetto al totale di pagine con lo stesso numero di immagini

import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

import numpy as np
from collections import defaultdict


from sklearn.cluster import KMeans
from itertools import combinations
from IPython.display import HTML, display
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, classification_report, accuracy_score

def euclidean_distance(x,y): # x = [x1, x2], y = [y1, y2]
    dist = np.sqrt((x[0] - y[0])**2 + (x[1] - y[1])**2)
    return dist

def list_combinations(items, n=2):
    return list(combinations(items, n))



def max_sum_dist(pairs, points_dataset):
    max_sum = 0
    max_pair = None
    for pair in pairs:
        dist_sum = sum_distances(pair, points_dataset)
        if dist_sum > max_sum:
            max_sum = dist_sum
            max_pair = pair
    return max_pair, max_sum

from scipy.optimize import linear_sum_assignment

def sum_distances(pair, points_dataset, kind='euclidean'):

    # standard
    if kind == 'euclidean':
        
        name1, name2 = pair
        pts1 = [pt for pt, _, _ in sorted((p, lbl, img) for p, lbl, img in points_dataset if img == name1)]
        pts2 = [pt for pt, _, _ in sorted((p, lbl, img) for p, lbl, img in points_dataset if img == name2)]
        dists = [euclidean_distance(p1, p2) for p1, p2 in zip(pts1, pts2)]
        return sum(dists)

    # linear sum
    elif kind == 'linear_sum':

        name1, name2 = pair
        pts1 = np.array([pt for pt, _, img in points_dataset if img == name1])
        pts2 = np.array([pt for pt, _, img in points_dataset if img == name2])

        if len(pts1) != len(pts2) or len(pts1) == 0:
            return float('inf')  # mismatched counts shouldn't be compared at all

        cost = np.linalg.norm(pts1[:, None, :] - pts2[None, :, :], axis=2)
        row_ind, col_ind = linear_sum_assignment(cost)
        return cost[row_ind, col_ind].sum()

def prep_points(data, selected_cols, n_images):
    
    data_selected = data[selected_cols]

    points_list = []
    points_dataset = []

    for col in selected_cols:
        col_data = data_selected[col].dropna()
        for item in col_data:
            if isinstance(item, dict) and item.get("class") == "image":
                cx, cy = item.get("center", [None, None])
                if cx is not None and cy is not None:
                    points_list.append([cx, cy])
                    points_dataset.append([[cx, cy], col])

    points = np.array(points_list)
    kmeans = KMeans(n_clusters=n_images, random_state=0) 
    labels = kmeans.fit_predict(points)

    points_dataset = [[pt, lbl, img] for (pt, img), lbl in zip(points_dataset, labels)]

    return points_dataset, points_list, points, labels, kmeans

def display_pages(page_list):
    # load excel and filter rows by page_list
    xlsx_path = "/home/rocco/dev/dh/periodical-segmentation/data/sets/xlsx/Cdp values.xlsx"
    df_xlsx = pd.read_excel(xlsx_path)

    # match annotated_image with any page name (without extension)
    page_bases = [os.path.splitext(p)[0] for p in page_list]
    pattern = "|".join(map(repr, page_bases)).replace("'", "")
    filtered = df_xlsx[df_xlsx["annotated_image"].astype(str).str.contains(pattern, na=False)]

    # render images inline (assumes annotated_image is a URL or path)

    def img_tag(src, width=200):
        return f'<img src="{src}" width="{width}">'

    display_cols = [
        "periodical",
        "year",
        "issue",
        "id",
        "n_images",
        "area_percentage",
        "image",
    ]

    styled = filtered[display_cols].copy()
    styled["image"] = styled["image"].apply(img_tag)

    display(HTML(styled.to_html(escape=False, index=False)))

def count_images(data, selected_cols):
    # the number of clusters is defined based on the number of images present in the given examples

    image_counts = {col: sum(1 for item in data[col].dropna() if isinstance(item, dict) and item.get("class") == "image") for col in selected_cols}
    return max(set(image_counts.values()), key=list(image_counts.values()).count) 

def random_cal(n, template, eval_data, templates= [
    "centro", # 1
    "diago scende 2", # 2
    "diago sale", # 2
    "alto+centro", # 2
    "triangle iso", # 3
    "sx-sx-dx", # 3
    "triangle dx-sx-dx", # 3
    "diago scende 3", # 3
    "a V x2" # 6
]):
    # n = number of examples to select
    # template = template to evaluate
    # templates = list of all templates

    if templates:
        if template not in templates:
            raise ValueError(f"Template '{template}' not found in templates list.")

    candidates = eval_data.loc[eval_data["layout"] == template, "annotated_image"].dropna().tolist()

    if len(candidates) == 0:
        return []

    selected_examples = pd.Series(candidates).sample(n=min(n, len(candidates)), random_state=None).tolist()

    if '.jpg' not in selected_examples[0]: selected_examples = [f"{col}.jpg" for col in selected_examples]
    
    return selected_examples


def plot_cal(selected_cols, dirname, data, plot=True):

    # _orig_subplots = plt.subplots

    # def _subplots_with_overlay(*args, **kwargs):
    #     fig, ax = _orig_subplots(*args, **kwargs)

    #     base_path = os.path.join(
    #         dirname,
    #         "data",
    #         "segmentation",
    #         selected_cols[0].replace(".jpg", "_annotated.jpg"),
    #     )
    #     base_img = mpimg.imread(base_path)
    #     h0, w0 = base_img.shape[:2]

    #     for col in selected_cols:
    #         img_path = os.path.join(
    #             dirname,
    #             "data",
    #             "segmentation",
    #             col.replace(".jpg", "_annotated.jpg"),
    #         )
    #         if not os.path.exists(img_path):
    #             continue
    #         img = mpimg.imread(img_path)
    #         ax.imshow(img, extent=[0, w0, h0, 0], alpha=0.5, zorder=0)

    #     plt.subplots = _orig_subplots
    #     return fig, ax

    # plt.subplots = _subplots_with_overlay

    
    # height and width of the pages (assuming all pages have the same dimensions)

    img_path = os.path.join(dirname, "data", "segmentation", selected_cols[0].replace(".jpg", "_annotated.jpg"))
    if os.path.exists(img_path):

        # print(f"Image path: {img_path}")
        img = mpimg.imread(img_path)
        h, w = img.shape[:2]

    else:
        h, w = 1557, 1300

    if plot:

        pad_x = int(w * 0.05)
        pad_y = int(h * 0.05)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(-pad_x, w + pad_x)
        ax.set_ylim(h + pad_y, -pad_y)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)

        data_selected = data[selected_cols]

        palette = dict(zip(selected_cols, sns.color_palette("tab10", n_colors=len(selected_cols))))

        legend_handles = {}
        for col in selected_cols:
            col_data = data_selected[col].dropna()
            color = palette.get(col, None)
            for item in col_data:
                if isinstance(item, dict) and item.get("class") == "image":
                    
                    x0, y0, x1, y1 = item.get("box", [None, None, None, None])
                    cx, cy = item.get("center", [None, None])
                    if None in (x0, y0, x1, y1, cx, cy):
                        continue
                    rect = plt.Rectangle(
                        (x0, y0),
                        x1 - x0,
                        y1 - y0,
                        fill=False,
                        edgecolor=color,
                        linewidth=1            )
                    ax.add_patch(rect)
                    ax.scatter(cx, cy, s=5, color=color)
                    if col not in legend_handles:
                        legend_handles[col] = rect

        ax.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            fontsize=8,
            frameon=False
        )

    return h, w

def plot_kmeans(h, w, selected_cols, data, points, labels, plot=True):

    if plot:

        # plot clusters
        pad_x = int(w * 0.05)
        pad_y = int(h * 0.05)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(-pad_x, w + pad_x)
        ax.set_ylim(h + pad_y, -pad_y)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)

        data_selected = data[selected_cols]

        palette = dict(zip(selected_cols, sns.color_palette("tab10", n_colors=len(selected_cols))))

        legend_handles = {}
        for col in selected_cols:
            col_data = data_selected[col].dropna()
            color = palette.get(col, None)
            for item in col_data:
                if isinstance(item, dict) and item.get("class") == "image":
                    x0, y0, x1, y1 = item.get("box", [None, None, None, None])
                    cx, cy = item.get("center", [None, None])
                    if None in (x0, y0, x1, y1, cx, cy):
                        continue
                    rect = plt.Rectangle(
                        (x0, y0),
                        x1 - x0,
                        y1 - y0,
                        fill=False,
                        edgecolor=color,
                        linewidth=1            )
                    ax.add_patch(rect)
                    ax.scatter(cx, cy, s=5, color=color)
                    if col not in legend_handles:
                        legend_handles[col] = rect

        ax.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            fontsize=8,
            frameon=False
        )

        ax.scatter(points[:, 0], points[:, 1], c=labels, s=40, alpha=0.8, edgecolors="k", linewidths=0.3)

def select_n_images_corpus(data, selected_cols, n_images):
    # whole corpus
    n_images_pages = []
    corpus_points = []
    for col, values in data.items():
        if col not in selected_cols:
            col_data = data[col].dropna()

            image_count = sum(1 for item in col_data if isinstance(item, dict) and item.get("class") == "image")
            if image_count == n_images: 
                n_images_pages.append(col)

                
                for item in col_data:
                    if isinstance(item, dict) and item.get("class") == "image":
                        cx, cy = item.get("center", [None, None])
                        if cx is not None and cy is not None:
                            corpus_points.append([[cx, cy], col])


    # only select pages with three images
    # print(corpus_points)

    return n_images_pages

def search_old(tau, alpha, pages_w_n_images, selected_cols, data, n_images):

    altau = tau * alpha
    # print(altau)

    new_images_counter = 0
    new_images_counter1 = 0
    new_images_counter2 = 0

    ullalla = []
    pagess = []
    ts = []

    # print(f'tot 3 images: {len(pages_w_n_images)}')

    # cluster points
    for tb_eval in pages_w_n_images:
        eval_set = selected_cols + [tb_eval]
        points_dataset, points_list, points, labels, kmeans = prep_points(data, eval_set, n_images)
        max_pair, t = max_sum_dist(list_combinations(eval_set), points_dataset)

        # if t < tau:
        #     print(t, tau)
        #     display_pages([tb_eval])

        pagess.append(tb_eval)
        ts.append(t)


        if t == tau: 
            new_images_counter += 1
            ullalla.append(tb_eval)


            # print(t)
            # print(tau)
            # print(tb_eval)
            # # display_pages([tb_eval])
            # # input()
            # print('-------')

        elif t > tau:
            new_images_counter1 += 1

            if t < altau: # 610 sweet spot
                ullalla.append(tb_eval)
                # print(t)
                # print(altau)
                # print(tb_eval)
                # # display_pages([tb_eval])
                # # input()
                # print('-------')


        elif t < tau:
            new_images_counter2 += 1

        

    # print(new_images_counter)
    # print(new_images_counter1)
    # print(new_images_counter2)


    # NOTE: adding examlpes found does not make any sense
    # new_images_counter = 0
    # new_images_counter1 = 0
    # new_images_counter2 = 0

    # update examples with ullalla
    calset2 = selected_cols + ullalla

    return calset2, pagess, ts


def search(tau, alpha, pages_w_n_images, selected_cols, data, n_images):

    altau = tau * alpha

    new_images_counter = 0
    new_images_counter1 = 0
    new_images_counter2 = 0

    ullalla = []
    pagess = []
    ts = []

    for tb_eval in pages_w_n_images:

        # guard: skip pages whose image count doesn't match n_images,
        # predict them directly as "non-similar template"
        tb_n_images = sum(
            1 for item in data[tb_eval].dropna()
            if isinstance(item, dict) and item.get("class") == "image"
        )
        if tb_n_images != n_images:
            pagess.append(tb_eval)
            ts.append(None)          # no distance computed
            continue                  # not added to ullalla -> predicted non-similar

        eval_set = selected_cols + [tb_eval]
        points_dataset, points_list, points, labels, kmeans = prep_points(data, eval_set, n_images)
        max_pair, t = max_sum_dist(list_combinations(eval_set), points_dataset)

        pagess.append(tb_eval)
        ts.append(t)

        if t == tau:
            ullalla.append(tb_eval)
        elif t > tau and t < altau:
            ullalla.append(tb_eval)

    calset2 = selected_cols + ullalla
    return calset2, pagess, ts


def aggregate_reports(reports):
    """
    reports: list of classification_report dicts (output_dict=True)
    Returns: dict with mean and std for every leaf value, same nested structure
    """
    # Collect all values per (outer_key, inner_key) path
    collected = defaultdict(list)

    for report in reports:
        for outer_key, value in report.items():
            if isinstance(value, dict):
                for inner_key, v in value.items():
                    collected[(outer_key, inner_key)].append(v)
            else:
                # 'accuracy' is a flat float, not a dict
                collected[(outer_key, None)].append(value)

    # Rebuild nested structure with mean/std
    result = {}
    for (outer_key, inner_key), values in collected.items():
        arr = np.array(values)
        mean, std = arr.mean(), arr.std()

        if inner_key is None:
            result[outer_key] = {'mean': mean, 'std': std}
        else:
            result.setdefault(outer_key, {})[inner_key] = {'mean': mean, 'std': std}

    return result

def evaluate(N_EXAMPLES, ALPHA, TEMPLATE, eval_data, data, dirname, K_EXAMPLES=5):

    reports = []

    for i in range(K_EXAMPLES):
        selected_cols = random_cal(N_EXAMPLES, TEMPLATE, eval_data)

        print(f'{TEMPLATE} - iteration {i+1} - alpha {ALPHA} - n_examples {N_EXAMPLES}')

        selected_cols = random_cal(N_EXAMPLES, TEMPLATE, eval_data)
        h, w = plot_cal(selected_cols, dirname, data, plot=False)
        # most common number of images across the selected pages
        n_images = count_images(data, selected_cols) 

        # cluster points
        points_dataset, points_list, points, labels, kmeans = prep_points(data, selected_cols, n_images)
        plot_kmeans(h, w, selected_cols, data, points, labels, plot=False)
        max_pair, tau = max_sum_dist(list_combinations(selected_cols), points_dataset)
        three_images_pages = select_n_images_corpus(data, selected_cols, n_images)

        # restrict corpus to pages actually annotated in eval_data, so unlabeled
        # pages are not silently treated as ground-truth negatives
        eval_pages = set(eval_data["annotated_image"].dropna().astype(str))
        three_images_pages = [p for p in three_images_pages if p in eval_pages]

        calset2, pagess, ts = search(tau, ALPHA, three_images_pages, selected_cols, data, n_images)
        in_template = eval_data.loc[eval_data["layout"].eq(TEMPLATE), "annotated_image"].dropna().tolist()

        corpus = set(three_images_pages)
        found = set(calset2)
        gt = set(in_template)

        # print(len(corpus))
        # print(len(found))
        # print(len(gt))

        intersection = gt & found
        # print(f"Intersection size: {len(intersection)}")
        # print(sorted(intersection))



        # --- NEW: print the similar pages found this iteration ---
        newly_found = found - set(selected_cols)   # exclude calibration pages themselves
        print(f"  calibration set ({len(selected_cols)}): {selected_cols}")
        print(f"  predicted similar ({len(newly_found)}): {sorted(newly_found)}")
        print(f"  correct matches  ({len(intersection)}): {sorted(intersection)}")
        print(f"  false positives  ({len(newly_found - gt)}): {sorted(newly_found - gt)}")
        print()
        # --- NEW

        

        y_true = [1 if p in gt else 0 for p in corpus]
        y_pred = [1 if p in found else 0 for p in corpus]

        # true vs predicted
        # TN FP
        # FN TP

        # print(accuracy_score(y_true, y_pred))

        # print(confusion_matrix(y_true, y_pred))

        # print(classification_report(y_true, y_pred))

        reports.append(classification_report(y_true, y_pred, labels=[0, 1],
                                        output_dict=True, digits=4))
        

    return reports

def display_aggregated_report(agg, digits=3):
    """
    agg: dict produced by aggregate_reports()
    Displays a DataFrame styled like classification_report, with "mean±std" cells.
    """
    metrics = ['precision', 'recall', 'f1-score', 'support']
    class_keys = [k for k in agg.keys() if k not in ('accuracy', 'macro avg', 'weighted avg')]
    summary_keys = [k for k in ('macro avg', 'weighted avg') if k in agg]

    def fmt(m, s, is_support=False):
        if is_support:
            return f"{m:.0f}"
        return f"{m:.{digits}f}±{s:.{digits}f}"

    rows = {}

    for k in class_keys:
        rows[k] = {m: fmt(agg[k][m]['mean'], agg[k][m]['std'], m == 'support') for m in metrics}

    if 'accuracy' in agg:
        acc = agg['accuracy']
        support_mean = agg[summary_keys[0]]['support']['mean'] if summary_keys else None
        rows['accuracy'] = {
            'precision': '',
            'recall': '',
            'f1-score': fmt(acc['mean'], acc['std']),
            'support': f"{support_mean:.0f}" if support_mean is not None else ''
        }

    for k in summary_keys:
        rows[k] = {m: fmt(agg[k][m]['mean'], agg[k][m]['std'], m == 'support') for m in metrics}

    df = pd.DataFrame(rows).T[metrics]
    # display(df)
    return df