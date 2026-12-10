/*
Copyright 2025 The Kubernetes Authors.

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

package env

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"strings"
)

// ParseEnv opens envFilePath and parses key using ParseEnvFromReader.
func ParseEnv(envFilePath, key string) (string, bool, error) {
	file, err := os.Open(envFilePath)
	if err != nil {
		return "", false, fmt.Errorf("failed to open environment variable file %q: %w", envFilePath, err)
	}
	defer func() { _ = file.Close() }()
	return ParseEnvFromReader(file, envFilePath, key)
}

// ParseEnvFromReader implements a strict parser for environment files using a subset of POSIX shell syntax.
// The parser enforces that all variable values must be enclosed in single quotes.
//
// Supported format:
//   - VAR='value' - Values must be enclosed in single quotes
//   - Content within single quotes is preserved literally (no escape sequences or expansions)
//   - Multi-line values are supported (newlines within single quotes are preserved)
//   - Inline comments after the closing quote require a separating space or tab (e.g., VAR='value' # comment)
//   - Leading whitespace before the variable name is ignored
//   - Blank lines (including those with only whitespace) are ignored when not within quotes
//   - Lines starting with '#' are treated as comments and ignored
//   - Whitespace before '=' is invalid (e.g., VAR = 'value' is rejected)
//   - Whitespace after '=' followed by nothing or a comment assigns an empty string (e.g., VAR= # comment)
//   - Any other content after that whitespace is invalid (e.g., VAR= 'value' is rejected)
//
// envFilePath is used only for error messages. The returned bool reports whether
// the key was present, which distinguishes a key with an empty value from a key
// that is absent.
func ParseEnvFromReader(r io.Reader, envFilePath, key string) (string, bool, error) {
	scanner := bufio.NewScanner(r)
	lineNum := 0

	for scanner.Scan() {
		lineNum++
		line := scanner.Text()
		line = strings.TrimLeft(line, " \t")

		// Skip blank lines
		if line == "" {
			continue
		}

		// Skip comments
		if strings.HasPrefix(line, "#") {
			continue
		}

		eqIdx := strings.Index(line, "=")
		if eqIdx == -1 {
			return "", false, fmt.Errorf("invalid environment variable format at line %d: missing '='", lineNum)
		}

		// Variable name must not contain whitespace or trailing whitespace before '='
		varNamePart := line[:eqIdx]
		varName := strings.TrimRight(varNamePart, " \t")
		if varName == "" {
			return "", false, fmt.Errorf("invalid environment variable format at line %d: empty variable name", lineNum)
		}

		// If trimming removed whitespace, it means there was whitespace before '='
		if varNamePart != varName {
			return "", false, fmt.Errorf("invalid environment variable format at line %d: whitespace before '=' is not allowed", lineNum)
		}
		valuePart := line[eqIdx+1:]

		// In POSIX shell, whitespace after '=' ends the assignment with an empty value.
		// A comment may follow, but anything else is a separate word: bash runs
		// KEY= 'val' as the command val, so that form is a syntax error here.
		if trimmedValue := strings.TrimLeft(valuePart, " \t"); trimmedValue != valuePart {
			if trimmedValue != "" && !strings.HasPrefix(trimmedValue, "#") {
				return "", false, fmt.Errorf("invalid environment variable format at line %d: unexpected content after whitespace following '='", lineNum)
			}
			if varName == key {
				return "", true, nil
			}
			continue
		}

		// Value must start with single quote
		if !strings.HasPrefix(valuePart, "'") {
			return "", false, fmt.Errorf("invalid environment variable format at line %d: value must be enclosed in single quotes", lineNum)
		}

		// Find the closing single quote (may span multiple lines)
		var valueBuilder strings.Builder
		rest := valuePart[1:]
		startLineNum := lineNum

		for {
			closingIdx := strings.Index(rest, "'")
			if closingIdx != -1 {
				valueBuilder.WriteString(rest[:closingIdx])
				afterQuote := rest[closingIdx+1:]
				trimmedAfterQuote := strings.TrimLeft(afterQuote, " \t")
				// Without separating whitespace, '#' is part of the shell value, not a comment.
				blankAfterQuote := trimmedAfterQuote != afterQuote
				isComment := blankAfterQuote && strings.HasPrefix(trimmedAfterQuote, "#")
				if trimmedAfterQuote != "" && !isComment {
					return "", false, fmt.Errorf("invalid environment variable format at line %d: unexpected content after closing quote", lineNum)
				}

				if varName == key {
					return valueBuilder.String(), true, nil
				}
				break
			}

			valueBuilder.WriteString(rest)
			valueBuilder.WriteString("\n")
			if !scanner.Scan() {
				return "", false, fmt.Errorf("invalid environment variable format starting at line %d: unclosed single quote", startLineNum)
			}
			lineNum++
			rest = scanner.Text()
		}
	}

	if err := scanner.Err(); err != nil {
		return "", false, fmt.Errorf("error reading environment variable file %q: %w", envFilePath, err)
	}

	return "", false, nil
}
