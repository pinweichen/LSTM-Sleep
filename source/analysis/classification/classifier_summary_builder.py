from source.analysis.classification.classifier_service import ClassifierService
from source.analysis.classification.classifier_summary import ClassifierSummary
from source.analysis.setup.attributed_classifier import AttributedClassifier
from source.analysis.setup.data_split import DataSplit
from source.analysis.setup.feature_type import FeatureType
from source.analysis.setup.subject_builder import SubjectBuilder
from source.analysis.setup.train_test_splitter import TrainTestSplitter


class SleepWakeClassifierSummaryBuilder(object):
    @staticmethod
    def run_feature_sets(data_splits: [DataSplit], subject_dictionary, attributed_classifier: AttributedClassifier,
                         feature_sets: [[FeatureType]]):
        performance_dictionary = {}
        for feature_set in feature_sets:
            raw_performance_results = ClassifierService.run_sw(data_splits, attributed_classifier,
                                                               subject_dictionary, feature_set)
            performance_dictionary[tuple(feature_set)] = raw_performance_results

        return ClassifierSummary(attributed_classifier, performance_dictionary)

    @staticmethod
    def build_leave_one_out(attributed_classifier: AttributedClassifier,
                            feature_sets: [[FeatureType]]) -> ClassifierSummary:
        """
        Leave-one-subject-out (LOSO) cross-validation.
        Each fold withholds exactly one subject for testing.
        Works with any N subjects; no age/stratification variable needed.
        """
        subject_dictionary = SubjectBuilder.get_subject_dictionary()
        subject_ids = list(subject_dictionary.keys())
        print(f'Running LOSO CV across {len(subject_ids)} subjects...')

        # TrainTestSplitter.leave_one_out already implemented for exactly this case
        data_splits = TrainTestSplitter.leave_one_out(subject_ids)

        return SleepWakeClassifierSummaryBuilder.run_feature_sets(
            data_splits, subject_dictionary, attributed_classifier, feature_sets
        )

    @staticmethod
    def build_leave_multiple_out(attributed_classifier: AttributedClassifier,
                                 feature_sets: [[FeatureType]], kfold: int) -> ClassifierSummary:
        """
        k-fold cross-validation (kfold groups of subjects).
        Uses random stratification — does NOT require age feature.
        For true LOSO call build_leave_one_out() instead.
        """
        subject_dictionary = SubjectBuilder.get_subject_dictionary()
        subject_ids = list(subject_dictionary.keys())
        print(f'Running {kfold}-fold CV across {len(subject_ids)} subjects...')

        # by_number splits into ceil(N/test_index) folds where each test set
        # has test_index subjects. To get kfold folds, test_index = N // kfold.
        import math
        test_index = max(1, math.ceil(len(subject_ids) / kfold))
        data_splits = TrainTestSplitter.by_number(subject_ids, test_index)

        return SleepWakeClassifierSummaryBuilder.run_feature_sets(
            data_splits, subject_dictionary, attributed_classifier, feature_sets
        )


class MultiClassClassifierSummaryBuilder(object):

    @staticmethod
    def run_feature_sets(data_splits: [DataSplit], subject_dictionary, attributed_classifier: AttributedClassifier,
                         feature_sets: [[FeatureType]]):
        performance_dictionary = {}
        for feature_set in feature_sets:
            raw_performance_results = ClassifierService.run_four_class(data_splits, attributed_classifier,
                                                                       subject_dictionary, feature_set)
            performance_dictionary[tuple(feature_set)] = raw_performance_results

        return ClassifierSummary(attributed_classifier, performance_dictionary)

    @staticmethod
    def build_leave_one_out(attributed_classifier: AttributedClassifier,
                            feature_sets: [[FeatureType]]) -> ClassifierSummary:
        subject_dictionary = SubjectBuilder.get_subject_dictionary()
        subject_ids = list(subject_dictionary.keys())
        print(f'Running LOSO CV across {len(subject_ids)} subjects...')
        data_splits = TrainTestSplitter.leave_one_out(subject_ids)
        return MultiClassClassifierSummaryBuilder.run_feature_sets(
            data_splits, subject_dictionary, attributed_classifier, feature_sets
        )

    @staticmethod
    def build_leave_multiple_out(attributed_classifier: AttributedClassifier,
                                 feature_sets: [[FeatureType]], kfold: int) -> ClassifierSummary:
        subject_dictionary = SubjectBuilder.get_subject_dictionary()
        subject_ids = list(subject_dictionary.keys())
        import math
        test_index = max(1, math.ceil(len(subject_ids) / kfold))
        data_splits = TrainTestSplitter.by_number(subject_ids, test_index)
        return MultiClassClassifierSummaryBuilder.run_feature_sets(
            data_splits, subject_dictionary, attributed_classifier, feature_sets
        )
