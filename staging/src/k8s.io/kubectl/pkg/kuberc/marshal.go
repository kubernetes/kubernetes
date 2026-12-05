/*
Copyright 2024 The Kubernetes Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package kuberc

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	utilyaml "k8s.io/apimachinery/pkg/util/yaml"
	"k8s.io/klog/v2"
	"k8s.io/kubectl/pkg/config"
	"k8s.io/kubectl/pkg/config/scheme"
	v1 "k8s.io/kubectl/pkg/config/v1"
	"k8s.io/kubectl/pkg/config/v1alpha1"
	"k8s.io/kubectl/pkg/config/v1beta1"
)

// decodePreference iterates over the yamls in kuberc file to find the first supported Preference version.
// Once it finds, it returns the internal object as well as accumulated errors during the iteration.
func decodePreference(kubercFile string) (*config.Preference, error) {
	kubercBytes, err := os.ReadFile(kubercFile)
	if err != nil {
		return nil, err
	}

	attemptedItems := 0
	reader := utilyaml.NewYAMLReader(bufio.NewReader(bytes.NewBuffer(kubercBytes)))
	for {
		doc, readErr := reader.Read()
		if errors.Is(readErr, io.EOF) {
			// no more entries, expected when we reach the end of the file
			break
		}
		if readErr != nil {
			// other errors are fatal
			return nil, readErr
		}
		if len(bytes.TrimSpace(doc)) == 0 {
			// empty item, ignore
			continue
		}
		// remember we attempted
		attemptedItems++
		pref, gvk, strictDecodeErr := scheme.StrictCodecs.UniversalDecoder().Decode(doc, nil, nil)
		if strictDecodeErr != nil {
			var lenientDecodeErr error
			pref, gvk, lenientDecodeErr = scheme.LenientCodecs.UniversalDecoder().Decode(doc, nil, nil)
			if lenientDecodeErr != nil {
				// both strict and lenient failed
				// verbose log the error with the most information about this item and continue
				klog.V(5).Infof("kuberc: strict decoding error for entry %d in %s: %v", attemptedItems, kubercFile, strictDecodeErr)
				continue
			}
		}

		// check expected GVK, if bad, verbose log and continue
		expectedGK := schema.GroupKind{
			Group: config.SchemeGroupVersion.Group,
			Kind:  "Preference",
		}
		if gvk.GroupKind() != expectedGK {
			klog.V(5).Infof("kuberc: unexpected GroupVersionKind for entry %d in %s: %v", attemptedItems, kubercFile, gvk)
			continue
		}

		// check expected go type, if bad, verbose log and continue
		preferences, ok := pref.(*config.Preference)
		if !ok {
			klog.V(5).Infof("kuberc: unexpected object type %T for entry %d in %s", pref, attemptedItems, kubercFile)
			continue
		}

		if gvk.GroupVersion() == v1alpha1.SchemeGroupVersion || gvk.GroupVersion() == v1beta1.SchemeGroupVersion {
			klog.V(5).Infof("kuberc: %s is deprecated, use %s instead", gvk.GroupVersion(), v1.SchemeGroupVersion)
		}

		// we have a usable preferences to return
		klog.V(5).Infof("kuberc: using entry %d (%s) in %s", attemptedItems, gvk.GroupVersion(), kubercFile)
		return preferences, strictDecodeErr
	}

	if attemptedItems > 0 {
		return nil, fmt.Errorf("no valid preferences found in %s, use --v=5 to see details", kubercFile)
	}

	// empty doc
	klog.V(5).Infof("kuberc: no preferences found in %s", kubercFile)
	return nil, nil
}

// LoadPreference loads the kuberc file, and returns v1.Preference object
func LoadPreference(kubercFile string) (*v1.Preference, error) {
	internal, err := decodePreference(kubercFile)
	if err != nil {
		return nil, err
	}
	prefs, err := scheme.Scheme.ConvertToVersion(internal, v1.SchemeGroupVersion)
	if err != nil {
		return nil, fmt.Errorf("error converting Preferences to v1.Preferences: %w", err)
	}
	return prefs.(*v1.Preference), nil
}

// SavePreference saves the preference to the kuberc file
func SavePreference(pref *v1.Preference, kubercFile string, out io.Writer) error {
	dir := filepath.Dir(kubercFile)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed to create directory %s: %w", dir, err)
	}
	file, err := os.OpenFile(kubercFile, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0644)
	if err != nil {
		return fmt.Errorf("failed to write kuberc file: %w", err)
	}
	defer file.Close() // nolint:errcheck

	const mediaType = runtime.ContentTypeYAML
	yamlInfo, _ := runtime.SerializerInfoForMediaType(scheme.StrictCodecs.SupportedMediaTypes(), mediaType)
	encoder := scheme.StrictCodecs.EncoderForVersion(yamlInfo.Serializer, v1.SchemeGroupVersion)
	if err := encoder.Encode(pref, file); err != nil {
		return fmt.Errorf("failed to marshal preferences: %w", err)
	}
	if err := file.Close(); err != nil {
		return fmt.Errorf("failed to close kuberc file %s: %w", kubercFile, err)
	}

	fmt.Fprintf(out, "Updated %s\n", kubercFile) // nolint:errcheck
	return nil
}

// CreateDefaultPreference returns Preference object with
// some default configurations.
func CreateDefaultPreference() *v1.Preference {
	return &v1.Preference{
		TypeMeta: metav1.TypeMeta{
			APIVersion: "kubectl.config.k8s.io/v1",
			Kind:       "Preference",
		},
		Defaults: []v1.CommandDefaults{
			{
				Command: "apply",
				Options: []v1.CommandOptionDefault{
					{
						Name:    "server-side",
						Default: "true",
					},
				},
			},
			{
				Command: "delete",
				Options: []v1.CommandOptionDefault{
					{
						Name:    "interactive",
						Default: "true",
					},
				},
			},
		},
		CredentialPluginPolicy: v1.PluginPolicyDenyAll,
	}
}
