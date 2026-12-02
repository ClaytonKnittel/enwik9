#include "src/token.h"

#include <string_view>
#include <vector>

std::vector<Token> Token::Tokenize(std::string_view input) {
  std::vector<Token> result;
  result.reserve(input.size() + 1);
  for (char c : input) {
    result.push_back(Token::Ascii(c));
  }
  result.push_back(Token::end());
  return result;
}
