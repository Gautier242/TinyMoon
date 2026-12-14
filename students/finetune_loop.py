"""Calibrate batch normalization before measuring and archiving TinyNAS weights."""

from unittest import mock

import tinynas_supernet as tinynas


def fine_tune_with_epoch_zero():
    """Before fine-tuning: chosen subnet extracted, BN recalibrated, Moon_7 and Moon_8; weights epoch-00.pth.
    Then each fine-tuning epoch measured and archived with BN recalibrated.

    Separates a collapse due to extraction from a collapse due to fine-tuning and keeps a fallback.
    """
    def fine_tune_student(args, supernet, network_spec, teacher, splits, device, directory, _origin=tinynas.fine_tune_student):
        file_path = directory / 'epoch-00.json'
        if not file_path.is_file():
            extracted = tinynas.extracted_model(supernet, network_spec)
            tinynas.recalibrate(extracted, splits, args)
            measurements = tinynas.measure_model(extracted, splits, args, device)
            tinynas.save_checkpoint(directory / 'weights' / 'epoch-00.pth', extracted.state_dict())
            tinynas.write_json(file_path, dict(epoch=0, network=tinynas.network_to_dict(network_spec),
                                            protocol='extracted subnet, BN recalibrated, before any fine-tuning '
                                                      'epoch', **measurements))
            del extracted

        def measure_recalibrated(model, splits_, args_, device_, _measure=tinynas.measure_model):
            # In train(), BN normalizes per batch: only the measurements (and the weights archived right after)
            # read the statistics; the micro-batch-1 EMA ones are replaced, as in the supernet.
            tinynas.recalibrate(model, splits_, args_)
            return _measure(model, splits_, args_, device_)
        with mock.patch.object(tinynas, 'measure_model', measure_recalibrated):
            history = _origin(args, supernet, network_spec, teacher, splits, device, directory)
        history['bn'] = 'recalibrated before each measurement'
        tinynas.write_json(directory / 'summary.json', history)
        return history
    return fine_tune_student
