"""مولّد تلقائياً — مكتبة skforecast لـ APL.

مكتبة skforecast للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية skforecast، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

SKFORECAST_FUNCS = {
    "سكفوريكاست_فيتور_سيليكتيون_فيتور_سيليكتيون_سيليكت_فيتوريس": "skforecast.feature_selection.feature_selection.select_features",
    "سكفوريكاست_فيتور_سيليكتيون_فيتور_سيليكتيون_سيليكت_فيتوريس_مولتيسيريس": "skforecast.feature_selection.feature_selection.select_features_multiseries",
    "سكفوريكاست_ميتريكس_ميتريكس_أضف_ي_ترين_ارجومينت": "skforecast.metrics.metrics.add_y_train_argument",
    "سكفوريكاست_ميتريكس_ميتريكس_إنشاء_متوسط_بينبال_لوس": "skforecast.metrics.metrics.create_mean_pinball_loss",
    "سكفوريكاست_ميتريكس_ميتريكس_روت_متوسط_سكواريد_سكاليد_خطأ": "skforecast.metrics.metrics.root_mean_squared_scaled_error",
    "سكفوريكاست_ميتريكس_ميتريكس_كالكولات_كوفيراج": "skforecast.metrics.metrics.calculate_coverage",
    "سكفوريكاست_ميتريكس_ميتريكس_كربس_فروم_بريديكتيونس": "skforecast.metrics.metrics.crps_from_predictions",
    "سكفوريكاست_ميتريكس_ميتريكس_كربس_فروم_كوانتيليس": "skforecast.metrics.metrics.crps_from_quantiles",
    "سكفوريكاست_ميتريكس_ميتريكس_متماثل_متوسط_ابسولوت_بيرسينتاج_خطأ": "skforecast.metrics.metrics.symmetric_mean_absolute_percentage_error",
    "سكفوريكاست_ميتريكس_ميتريكس_متوسط_ابسولوت_سكاليد_خطأ": "skforecast.metrics.metrics.mean_absolute_scaled_error",
    "سكفوريكاست_ميتريكس_ميتريكس_ويغتيد_ينتيرفال_سكور": "skforecast.metrics.metrics.weighted_interval_score",
    "سكفوريكاست_ميتريكس_ميتريكس_وينكلير_سكور": "skforecast.metrics.metrics.winkler_score",
    "سكفوريكاست_وتيلس_وتيلس_اليجن_سيريس_اند_يكسوج_مولتيسيريس": "skforecast.utils.utils.align_series_and_exog_multiseries",
    "سكفوريكاست_وتيلس_وتيلس_بريبار_ستيبس_ديريكت": "skforecast.utils.utils.prepare_steps_direct",
    "سكفوريكاست_وتيلس_وتيلس_بريبار_ليفيلس_مولتيسيريس": "skforecast.utils.utils.prepare_levels_multiseries",
    "سكفوريكاست_وتيلس_وتيلس_بريبروسيس_ليفيلس_سيلف_آخر_نافذة_مولتيسيريس": "skforecast.utils.utils.preprocess_levels_self_last_window_multiseries",
    "سكفوريكاست_وتيلس_وتيلس_تاريخ_إلى_فهرس_بوسيتيون": "skforecast.utils.utils.date_to_index_position",
    "سكفوريكاست_وتيلس_وتيلس_ترانسفورم_داتافرام": "skforecast.utils.utils.transform_dataframe",
    "سكفوريكاست_وتيلس_وتيلس_ترانسفورم_سيريس": "skforecast.utils.utils.transform_series",
    "سكفوريكاست_وتيلس_وتيلس_ترانسفورم_نومبي": "skforecast.utils.utils.transform_numpy",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_بريبروسيس_سيريس": "skforecast.utils.utils.check_preprocess_series",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_بريبروسيس_يكسوج_مولتيسيريس": "skforecast.utils.utils.check_preprocess_exog_multiseries",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_بريديكت_ينبوت": "skforecast.utils.utils.check_predict_input",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_ريسيدوالس_بير_بين": "skforecast.utils.utils.check_residuals_per_bin",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_ريسيدوالس_ينبوت": "skforecast.utils.utils.check_residuals_input",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_سيليكت_فيت_كوارجس": "skforecast.utils.utils.check_select_fit_kwargs",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_وبتيونال_ديبيندينسي": "skforecast.utils.utils.check_optional_dependency",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_ي": "skforecast.utils.utils.check_y",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_يكستراكت_قيم_اند_فهرس": "skforecast.utils.utils.check_extract_values_and_index",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_يكسوج": "skforecast.utils.utils.check_exog",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_يكسوج_دتيبيس": "skforecast.utils.utils.check_exog_dtypes",
    "سكفوريكاست_وتيلس_وتيلس_تشيك_ينتيرفال": "skforecast.utils.utils.check_interval",
    "سكفوريكاست_وتيلس_وتيلس_جلب_ستيل_ريبر_هتمل": "skforecast.utils.utils.get_style_repr_html",
    "سكفوريكاست_وتيلس_وتيلس_جلب_يكسوج_دتيبيس": "skforecast.utils.utils.get_exog_dtypes",
    "سكفوريكاست_وتيلس_وتيلس_حمّل_فوريكاستير": "skforecast.utils.utils.load_forecaster",
    "سكفوريكاست_وتيلس_وتيلس_ديبكوبي_فوريكاستير": "skforecast.utils.utils.deepcopy_forecaster",
    "سكفوريكاست_وتيلس_وتيلس_ساف_فوريكاستير": "skforecast.utils.utils.save_forecaster",
    "سكفوريكاست_وتيلس_وتيلس_سكال_كوريكتيون_عامل_ديفيرينتياتيون": "skforecast.utils.utils.scale_correction_factor_differentiation",
    "سكفوريكاست_وتيلس_وتيلس_سيليكت_ن_جوبس_فيت_فوريكاستير": "skforecast.utils.utils.select_n_jobs_fit_forecaster",
    "سكفوريكاست_وتيلس_وتيلس_شو_فيرسيونس": "skforecast.utils.utils.show_versions",
    "سكفوريكاست_وتيلس_وتيلس_ضبط_كبو_جبو_ديفيك": "skforecast.utils.utils.set_cpu_gpu_device",
    "سكفوريكاست_وتيلس_وتيلس_كاست_كاتبوست_كاتيجوريكال_كولومنس": "skforecast.utils.utils.cast_catboost_categorical_columns",
    "سكفوريكاست_وتيلس_وتيلس_كاست_كاتبوست_كاتيجوريكال_كولومنس_داتافرام": "skforecast.utils.utils.cast_catboost_categorical_columns_dataframe",
    "سكفوريكاست_وتيلس_وتيلس_كونفيجور_يستيماتور_كاتيجوريكال_فيتوريس": "skforecast.utils.utils.configure_estimator_categorical_features",
    "سكفوريكاست_وتيلس_وتيلس_مولتيفاريات_وقت_سيريس_كور": "skforecast.utils.utils.multivariate_time_series_corr",
    "سكفوريكاست_وتيلس_وتيلس_يستيماتور_يملك_ناتيف_نان_سوبورت": "skforecast.utils.utils.estimator_has_native_nan_support",
    "سكفوريكاست_وتيلس_وتيلس_يكسباند_فهرس": "skforecast.utils.utils.expand_index",
    "سكفوريكاست_وتيلس_وتيلس_يكسوج_إلى_ديريكت": "skforecast.utils.utils.exog_to_direct",
    "سكفوريكاست_وتيلس_وتيلس_يكسوج_إلى_ديريكت_نومبي": "skforecast.utils.utils.exog_to_direct_numpy",
    "سكفوريكاست_وتيلس_وتيلس_ينبوت_إلى_فرام": "skforecast.utils.utils.input_to_frame",
    "سكفوريكاست_وتيلس_وتيلس_ينيتياليز_ترانسفورمير_سيريس": "skforecast.utils.utils.initialize_transformer_series",
    "سكفوريكاست_وتيلس_وتيلس_ينيتياليز_ديفيرينتياتور_مولتيسيريس": "skforecast.utils.utils.initialize_differentiator_multiseries",
    "سكفوريكاست_وتيلس_وتيلس_ينيتياليز_لاجس": "skforecast.utils.utils.initialize_lags",
    "سكفوريكاست_وتيلس_وتيلس_ينيتياليز_نافذة_فيتوريس": "skforecast.utils.utils.initialize_window_features",
    "سكفوريكاست_وتيلس_وتيلس_ينيتياليز_ويغتس": "skforecast.utils.utils.initialize_weights",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_بيانات_ترانسفورماتيون_وارنينج": "skforecast.exceptions.exceptions.DataTransformationWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_بيانات_نوع_وارنينج": "skforecast.exceptions.exceptions.DataTypeWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_رونتيم_ديبريكاتيد": "skforecast.exceptions.exceptions.runtime_deprecated",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_ريتش_وارنينج_هاندلير": "skforecast.exceptions.exceptions.rich_warning_handler",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_ريسيدوالس_وساج_وارنينج": "skforecast.exceptions.exceptions.ResidualsUsageWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_ساف_حمّل_سكفوريكاست_وارنينج": "skforecast.exceptions.exceptions.SaveLoadSkforecastWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_سكفوريكاست_فيرسيون_وارنينج": "skforecast.exceptions.exceptions.SkforecastVersionWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_ضبط_وارنينجس_ستيل": "skforecast.exceptions.exceptions.set_warnings_style",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_فورمات_وارنينج_هاندلير": "skforecast.exceptions.exceptions.format_warning_handler",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_فيتور_اوت_من_مدى_وارنينج": "skforecast.exceptions.exceptions.FeatureOutOfRangeWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_لونج_ترينينج_وارنينج": "skforecast.exceptions.exceptions.LongTrainingWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_ليسينس_وارنينج": "skforecast.exceptions.exceptions.LicenseWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_ميسينج_قيم_وارنينج": "skforecast.exceptions.exceptions.MissingValuesWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_ميسينج_يكسوج_وارنينج": "skforecast.exceptions.exceptions.MissingExogWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_واحد_ستيب_اهيد_فاليداتيون_وارنينج": "skforecast.exceptions.exceptions.OneStepAheadValidationWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_ونكنون_ليفيل_وارنينج": "skforecast.exceptions.exceptions.UnknownLevelWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_يجنوريد_ارجومينت_وارنينج": "skforecast.exceptions.exceptions.IgnoredArgumentWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_يكسوجيناوس_ينتيربريتاتيون_وارنينج": "skforecast.exceptions.exceptions.ExogenousInterpretationWarning",
    "سكفوريكاست_يكسيبتيونس_يكسيبتيونس_ينبوت_نوع_وارنينج": "skforecast.exceptions.exceptions.InputTypeWarning",
}

SKFORECAST_CONSTS = {
    "سكفوريكاست_إحصاءات_TYPE_تشيكينج": "skforecast.stats.TYPE_CHECKING",
}

IMPORT_MODULES = ['skforecast', 'skforecast.datasets.datasets', 'skforecast.exceptions.exceptions', 'skforecast.feature_selection.feature_selection', 'skforecast.metrics.metrics', 'skforecast.stats', 'skforecast.utils.utils']
IMPORT_CHECK = r"(?<![\w.])(?:skforecast)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

SKFORECAST_HELP = [
    "# skforecast - مكتبة skforecast للغة APL",
]

_SKFORECAST_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _skforecast_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in SKFORECAST_CONSTS:
        return SKFORECAST_CONSTS[word]
    if word in SKFORECAST_FUNCS:
        return SKFORECAST_FUNCS[word] + (open_paren or "")
    return match.group(0)


def SKFORECAST_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _SKFORECAST_TOKEN.sub(_skforecast_replace, text)
